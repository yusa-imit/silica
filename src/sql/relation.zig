//! What a statement does to a table, a view, an index or a sequence as a whole: DROP with what
//! depends on it, a new name for an index, OWNER TO, TRUNCATE ... CASCADE and COMMENT ON. The four
//! share their names.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const catalog = @import("catalog.zig");
const column_names = @import("column_names.zig");
const constraint_mod = @import("constraint.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const Dependents = @import("dependents.zig").Dependents;
const enum_type = @import("enum_type.zig");
const extension = @import("extension.zig");
const foreign_key = @import("foreign_key.zig");
const index_rule = @import("index_rule.zig");
const notice = @import("notice.zig");
const partition = @import("partition.zig");
const partition_alter = @import("partition_alter.zig");
const partition_attach = @import("partition_attach.zig");
const partition_define = @import("partition_define.zig");
const rewrite = @import("rewrite.zig");
const routine = @import("routine.zig");
const rule_text = @import("rule_text.zig");
const schema = @import("schema.zig");
const hasName = foreign_key.hasTable;
const sequence = @import("sequence.zig");
const stored_text = @import("stored_text.zig");
const system_catalog = @import("system_catalog.zig");
const trigger = @import("trigger.zig");
const TableInfo = catalog.TableInfo;
const typing = @import("typing.zig");
const view_text = @import("view_text.zig");
const with_query = @import("with_query.zig");

pub const Kind = enum { table, view, @"materialized view", index, sequence, @"composite type" };

/// Null if nothing has the name.
pub fn kindOf(db: *Database, name: []const u8) EngineError!?Kind {
    if (db.catalog.tableExists(name) catch |err| return Database.catalogError(err)) {
        const is_view = db.catalog.hasEntry(.materialized_view, name) catch |err|
            return Database.catalogError(err);
        return if (is_view) .@"materialized view" else .table;
    }
    if (db.catalog.viewExists(name) catch |err| return Database.catalogError(err)) return .view;
    // Whoever looks for an index reads the definitions of all tables.
    if (db.catalog.hasEntry(.sequence, name) catch |err| return Database.catalogError(err)) {
        return .sequence;
    }
    if (try db.findNamedIndex(name)) |found| {
        found.table.deinit(db.allocator);
        return .index;
    }
    if (try sequence.exists(db, name)) return .sequence;
    const is_type = db.catalog.hasEntry(.composite, name) catch |err|
        return Database.catalogError(err);
    return if (is_type) .@"composite type" else null;
}

fn checkKind(db: *Database, name: []const u8, wanted: Kind, found: Kind) EngineError!void {
    if (found == wanted) return;
    const article = if (wanted == .index) "an" else "a";
    const args = .{ schema.ownName(name), article, wanted };
    return db.refuse("42809", name, "\"{s}\" is not {s} {t}", args);
}

/// The object that a statement other than DROP names.
pub fn checkNamed(db: *Database, name: []const u8, wanted: Kind) EngineError!void {
    const found = try kindOf(db, name) orelse return notFound(db, name);
    if (found == .@"composite type" and (wanted == .table or wanted == .index)) {
        return db.refuse("42809", name, "\"{s}\" is a composite type", .{schema.ownName(name)});
    }
    try checkKind(db, name, wanted, found);
}

/// Whether the rows have a type of their own, with the name of the relation.
pub fn hasRowType(kind: ?Kind) bool {
    return kind == .table or kind == .view or kind == .@"materialized view";
}

/// Whether no query can read it, though it has a name and columns.
pub fn hasNoRows(kind: ?Kind) bool {
    return kind == .index or kind == .@"composite type";
}

pub fn checkRelation(db: *Database, name: []const u8) EngineError!void {
    if (try kindOf(db, name) == null) return notFound(db, name);
}

pub fn notFound(db: *Database, name: []const u8) EngineError {
    if (system_catalog.has(name)) return isOfSystem(db, name);
    const text = "relation \"{s}\" does not exist";
    return db.fail(EngineError.TableNotFound, name, text, .{schema.asked(name)});
}

/// For a statement that would change a table of the system.
pub fn isOfSystem(db: *Database, name: []const u8) EngineError {
    const text = "permission denied: \"{s}\" is a system catalog";
    return db.refuse("42501", name, text, .{name});
}

/// The object that DROP names, or null if the statement can do without it.
fn dropped(
    db: *Database,
    name: []const u8,
    wanted: Kind,
    if_exists: bool,
) EngineError!?Kind {
    const found = try kindOf(db, name) orelse {
        if (system_catalog.has(name)) return isOfSystem(db, name);
        if (if_exists) {
            try schema.tellMissing(db, @tagName(wanted), name);
            return null;
        }
        try schema.checkThere(db, schema.split(name).schema);
        const text = "{t} \"{s}\" does not exist";
        const args = .{ wanted, schema.ownName(name) };
        return if (wanted == .index)
            db.fail(EngineError.IndexNotFound, name, text, args)
        else
            db.fail(EngineError.TableNotFound, name, text, args);
    };
    checkKind(db, name, wanted, found) catch |err| {
        db.detail.suggest("Use DROP {s} to remove {s} {t}.", .{
            switch (found) {
                .table => "TABLE",
                .view => "VIEW",
                .@"materialized view" => "MATERIALIZED VIEW",
                .index => "INDEX",
                .sequence => "SEQUENCE",
                .@"composite type" => "TYPE",
            },
            if (found == .index) "an" else "a",
            found,
        });
        return err;
    };
    if (found == .view) try checkNotBrought(db, name);
    return found;
}

fn checkNotBrought(db: *Database, name: []const u8) EngineError!void {
    const of_extension = extension.ofView(&db.catalog, name) catch |err|
        return Database.catalogError(err);
    const own = (of_extension orelse return).name;
    const text = "cannot drop view {f} because extension {s} requires it";
    const err = db.fail(EngineError.DependentObjects, name, text, .{ schema.shown(name), own });
    db.detail.suggest("You can drop extension {s} instead.", .{own});
    return err;
}

// ── DROP ──

/// DROP TABLE, DROP VIEW and DROP MATERIALIZED VIEW
pub fn drop(
    db: *Database,
    arena: *ast.AstArena,
    kind: Kind,
    stmt: *const ast.DropStmt,
) EngineError!void {
    var going: Going = .{ .db = db, .arena = arena };
    for (stmt.names) |name| {
        _ = try dropped(db, name, kind, stmt.if_exists) orelse continue;
        _ = try going.add(if (kind == .view) &going.views else &going.tables, name);
        if (kind == .table) try going.addPartitions(name);
    }
    try going.addDependents();
    const reasons = going.reasons.items;
    if (reasons.len > 0 and !stmt.cascade) return going.refuse(kind, stmt);
    for (going.tables.items) |name| {
        try db.current_txn.?.deferred.checkTable(db, name, "DROP TABLE");
    }
    try going.tell();
    try going.drop(stmt.cascade);
}

/// Drops views for a CASCADE, with the ones that read them.
pub fn dropViews(
    db: *Database,
    arena: *ast.AstArena,
    names: []const []const u8,
) EngineError!void {
    var going: Going = .{ .db = db, .arena = arena };
    for (names) |name| {
        const kind = try kindOf(db, name) orelse continue;
        _ = try going.add(if (kind == .view) &going.views else &going.tables, name);
    }
    try going.addDependents();
    try going.drop(true);
}

/// Drops the views that an extension has brought, before it goes itself.
pub fn dropOfExtension(
    db: *Database,
    arena: *ast.AstArena,
    name: []const u8,
    views: []const []const u8,
    is_cascade: bool,
) EngineError!void {
    var going: Going = .{ .db = db, .arena = arena };
    for (views) |view| if (try kindOf(db, view) == .view) {
        _ = try going.add(&going.views, view);
    };
    try going.addDependents();
    if (going.reasons.items.len > 0 and !is_cascade) {
        const text = "cannot drop extension {s}" ++ others_depend ++ "it";
        const err = db.fail(EngineError.DependentObjects, name, text, .{name});
        try explain(db, arena.allocator(), going.reasons.items);
        return err;
    }
    try going.tell();
    try going.drop(true);
}

/// Drops what needs a column of a table for a CASCADE, or says that something does: the views that
/// read it, foreign keys, and the same of the generated columns that read it. It is up to the
/// caller to drop these columns, which the result has. Null if nothing needs the column.
pub fn dropUsersOf(
    db: *Database,
    arena: *ast.AstArena,
    table: *const TableInfo,
    column: []const u8,
    cascade: bool,
) EngineError!?[]const []const u8 {
    const gpa = arena.allocator();
    var going: Going = .{ .db = db, .arena = arena };
    try going.addUsersOf(table, column);
    var generated: std.ArrayList([]const u8) = .empty;
    for (table.columns) |*other| {
        // No generated column reads another one.
        if (!column_names.isIn(other.generated_expr, column)) continue;
        try generated.append(gpa, try gpa.dupe(u8, other.name));
        const text = "column {s} of table {f} depends on column {s} of table {f}";
        const name = schema.shown(table.name);
        try going.addReason(text, .{ other.name, name, column, name });
        try going.addUsersOf(table, other.name);
    }
    if (going.reasons.items.len == 0) return null;
    if (!cascade) {
        const text = "cannot drop column {s} of table {f}" ++ others_depend ++ "it";
        const args = .{ column, schema.shown(table.name) };
        const err = db.fail(EngineError.DependentObjects, column, text, args);
        try explain(db, gpa, going.reasons.items);
        return err;
    }
    try going.tell();
    try going.drop(true);
    return generated.items;
}

/// The tables and views that a DROP removes, with the foreign keys of tables that stay.
const Going = struct {
    db: *Database,
    arena: *ast.AstArena,
    tables: std.ArrayList([]const u8) = .empty,
    views: std.ArrayList([]const u8) = .empty,
    foreign_keys: std.ArrayList(foreign_key.Needing) = .empty,
    /// The policies and triggers that need them, and what names the types that their rows have.
    others: std.ArrayList(stored_text.Owner) = .empty,
    /// Why each of them goes that the statement does not name.
    reasons: std.ArrayList([]const u8) = .empty,

    /// False if it is there already.
    fn add(
        self: *Going,
        names: *std.ArrayList([]const u8),
        name: []const u8,
    ) Allocator.Error!bool {
        if (hasName(names.items, name)) return false;
        try names.append(self.arena.allocator(), name);
        return true;
    }

    /// The partitions go with their table, and nobody has to say so.
    fn addPartitions(self: *Going, name: []const u8) EngineError!void {
        const arena = self.arena.allocator();
        const partitions = partition.list(&self.db.catalog, arena, name) catch |err| switch (err) {
            error.InvalidSchemaData => return, // See `addForeignKeys`.
            else => return Database.catalogError(err),
        };
        for (partitions) |*own| {
            if (try self.add(&self.tables, own.name)) try self.addPartitions(own.name);
        }
    }

    fn addReason(self: *Going, comptime format: []const u8, args: anytype) Allocator.Error!void {
        const gpa = self.arena.allocator();
        try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, format, args));
    }

    fn addDependents(self: *Going) EngineError!void {
        const all_views = try viewsOf(self.db, self.arena);
        const gpa = self.arena.allocator();
        const tables = try gpa.dupe([]const u8, self.tables.items);
        const views = try gpa.dupe([]const u8, self.views.items);
        // Nothing else depends on a foreign key.
        for (tables) |name| try self.addForeignKeys(name);
        for (tables) |name| try self.addTyped(all_views, name);
        for (views) |name| try self.addTyped(all_views, name);
        for (tables) |name| try self.addReaders(all_views, name);
        for (views) |name| try self.addReaders(all_views, name);
        for (self.tables.items) |name| try self.addPoliciesOver(name, null);
        for (self.views.items) |name| try self.addPoliciesOver(name, null);
    }

    /// Adds the policies of other tables that read a table, a view or a column.
    fn addPoliciesOver(self: *Going, name: []const u8, column: ?[]const u8) EngineError!void {
        const kind = try kindOf(self.db, name) orelse .table;
        for (try rule_text.readersOf(self.db, self.arena, name, column)) |*policy| {
            if (hasName(self.tables.items, policy.table_name)) continue;
            const place: stored_text.Owner.OfTable = .{
                .table = policy.table_name,
                .name = policy.policy_name,
            };
            const is_known = for (self.others.items) |other| {
                if (other == .policy and isSamePlace(&other.policy, &place)) break true;
            } else false;
            if (is_known) continue;
            try self.others.append(self.arena.allocator(), .{ .policy = place });
            const own = .{ policy.policy_name, schema.shown(policy.table_name) };
            const from = schema.shown(name);
            if (column) |wanted| {
                const text = "policy {s} on table {f} depends on column {s} of {t} {f}";
                try self.addReason(text, own ++ .{ wanted, kind, from });
            } else {
                const text = "policy {s} on table {f} depends on {t} {f}";
                try self.addReason(text, own ++ .{ kind, from });
            }
        }
    }

    fn isSamePlace(a: *const stored_text.Owner.OfTable, b: *const stored_text.Owner.OfTable) bool {
        return std.mem.eql(u8, a.table, b.table) and std.mem.eql(u8, a.name, b.name);
    }

    /// Adds the foreign keys that name a column and the views that read it.
    fn addUsersOf(self: *Going, table: *const TableInfo, column: []const u8) EngineError!void {
        const db = self.db;
        const gpa = self.arena.allocator();
        const name = schema.shown(table.name);
        for (try foreign_key.namingOf(db, gpa, table, column)) |key| {
            try self.foreign_keys.append(gpa, key);
            const text = "constraint {s} on table {f} depends on column {s} of table {f}";
            try self.addReason(text, .{ key.constraint, schema.shown(key.table), column, name });
        }
        const all_views = try viewsOf(db, self.arena);
        for (try view_text.readersOf(db, self.arena, table.name, column, .its_place)) |*view| {
            const names = if (view.kind == .view) &self.views else &self.tables;
            if (!try self.add(names, view.name)) continue;
            const args = .{ view.kind, schema.shown(view.name), column, name };
            try self.addReason("{t} {f} depends on column {s} of table {f}", args);
            try self.addTyped(all_views, view.name);
            try self.addReaders(all_views, view.name);
        }
        for (try trigger.readersOf(db, self.arena, table.name, column, .all)) |own| {
            try self.others.append(gpa, .{ .trigger = own });
            const text = "trigger {s} on table {f} depends on column {s} of table {f}";
            try self.addReason(text, .{ own.name, name, column, name });
        }
        try self.addPoliciesOver(table.name, column);
        for (self.tables.items) |other| try self.addPoliciesOver(other, null);
        for (self.views.items) |other| try self.addPoliciesOver(other, null);
    }

    /// Adds what names the type that the rows of a table or a view have, such as a function that
    /// takes one.
    fn addTyped(self: *Going, all_views: []const View, name: []const u8) EngineError!void {
        const gpa = self.arena.allocator();
        var others: Dependents = .{ .db = self.db, .arena = self.arena };
        try others.addOfType(name);
        // No column, domain or other type can be made of such a type.
        assert(others.texts.items.len == others.reasons.items.len);
        for (others.texts.items, others.reasons.items) |owner, why| {
            switch (owner) {
                .view, .materialized_view => |view| {
                    const names = if (owner == .view) &self.views else &self.tables;
                    if (!try self.add(names, view)) continue;
                    try self.addTyped(all_views, view);
                    try self.addReaders(all_views, view);
                },
                else => {
                    const is_known = for (self.others.items) |known| {
                        if (std.meta.eql(known, owner)) break true;
                    } else false;
                    const table = owner.tableName();
                    const is_own = table != null and hasName(self.tables.items, table.?);
                    if (is_known or is_own) continue;
                    try self.others.append(gpa, owner);
                },
            }
            try self.reasons.append(gpa, why);
        }
    }

    fn addForeignKeys(self: *Going, name: []const u8) EngineError!void {
        const gpa = self.arena.allocator();
        const table = self.db.catalog.getTable(name) catch |err| switch (err) {
            // A damaged table can go too, although nobody knows what names it.
            error.InvalidSchemaData => return,
            else => return Database.catalogError(err),
        };
        defer table.deinit(self.db.allocator);
        try self.addKeysNaming(&table, name);
        var parent = try gpa.dupe(u8, table.parent);
        while (parent.len > 0 and !hasName(self.tables.items, parent)) {
            // A foreign key that names the parent names the rows of its partition.
            const above = try self.db.openTable(parent);
            defer above.deinit(self.db.allocator);
            try self.addKeysNaming(&above, name);
            parent = try gpa.dupe(u8, above.parent);
        }
    }

    /// `name` is the table that goes, which can be a partition of `table`.
    fn addKeysNaming(self: *Going, table: *const TableInfo, name: []const u8) EngineError!void {
        const gpa = self.arena.allocator();
        for (try foreign_key.namingOf(self.db, gpa, table, null)) |other| {
            if (hasName(self.tables.items, other.table)) continue;
            // It goes with the one of the parent.
            if (try foreign_key.isFromParent(self.db, &other)) continue;
            try self.foreign_keys.append(gpa, other);
            const text = "constraint {s} on table {f} depends on table {f}";
            const args = .{ other.constraint, schema.shown(other.table), schema.shown(name) };
            try self.addReason(text, args);
        }
    }

    /// Adds the views that read `name`, and the ones that read those.
    fn addReaders(self: *Going, all_views: []const View, name: []const u8) EngineError!void {
        for (all_views) |*view| {
            if (!view.reads(name)) continue;
            const names = if (view.kind == .view) &self.views else &self.tables;
            if (!try self.add(names, view.name)) continue;
            const kind = try kindOf(self.db, name) orelse .table;
            const args = .{ view.kind, schema.shown(view.name), kind, schema.shown(name) };
            try self.addReason("{t} {f} depends on {t} {f}", args);
            try self.addTyped(all_views, view.name);
            try self.addReaders(all_views, view.name);
        }
    }

    fn tell(self: *Going) EngineError!void {
        for (self.reasons.items) |reason| {
            const what = reason[0..std.mem.findLast(u8, reason, " depends on ").?];
            try notice.tellCascade(self.db, what);
        }
    }

    fn refuse(self: *Going, kind: Kind, stmt: *const ast.DropStmt) EngineError {
        const db = self.db;
        const name = stmt.names[0];
        const err = EngineError.DependentObjects;
        const refused = if (stmt.names.len == 1)
            db.fail(err, name, "cannot drop {t} {f}" ++ others_depend ++ "it", .{
                kind,
                schema.shown(name),
            })
        else
            db.fail(err, "", "cannot drop desired object(s)" ++ others_depend ++ "them", .{});
        try explain(db, self.arena.allocator(), self.reasons.items);
        return refused;
    }

    fn drop(self: *Going, cascade: bool) EngineError!void {
        const db = self.db;
        const gpa = self.arena.allocator();
        try constraint_mod.dropAll(db, gpa, self.foreign_keys.items);
        for (self.tables.items) |name| {
            const table = db.catalog.getTable(name) catch |err| switch (err) {
                error.InvalidSchemaData => continue,
                else => return Database.catalogError(err),
            };
            defer table.deinit(db.allocator);
            try foreign_key.forget(db, gpa, &table, &.{});
        }
        try sequence.dropOf(db, gpa, self.tables.items, null, cascade);
        for (self.views.items) |name| {
            db.catalog.dropView(name) catch |err| return Database.catalogError(err);
        }
        if (self.others.items.len > 0) {
            var others: Dependents = .{ .db = db, .arena = self.arena, .texts = self.others };
            try others.drop();
        }
        for (self.tables.items) |name| {
            db.catalog.dropTable(name, false) catch |err| return Database.catalogError(err);
        }
    }
};

pub const View = struct {
    name: []const u8,
    kind: Kind,
    /// Null if nobody can read it. Such a view depends on nothing.
    query: ?*const ast.SelectStmt,

    pub fn reads(self: *const View, name: []const u8) bool {
        return if (self.query) |query| with_query.readsTable(query, name) else false;
    }

    /// Whether it can only be there behind the other one.
    pub fn needs(self: *const View, other: []const u8) bool {
        return self.reads(other) or self.namesRowsOf(other);
    }

    /// Whether it names the type that the rows of a table have, as in `NULL::users`.
    pub fn namesRowsOf(self: *const View, table: []const u8) bool {
        const query = self.query orelse return false;
        return rewrite.any(RowTypes{ .table = table }, *const ast.SelectStmt, query);
    }
};

const RowTypes = struct {
    table: []const u8,

    pub const enters_queries = true;

    pub fn holds(self: RowTypes, expr: *const ast.Expr) ?bool {
        if (expr.* != .cast) return null;
        const row = expr.cast.modifier.composite orelse return null;
        return if (std.mem.eql(u8, row.name, self.table)) true else null;
    }
};

/// Both kinds of views.
pub fn viewsOf(db: *Database, arena: *ast.AstArena) EngineError![]const View {
    var views: std.ArrayList(View) = .empty;
    try addViews(db, arena, &views, .view, .view);
    try addViews(db, arena, &views, .materialized_view, .@"materialized view");
    return views.items;
}

fn addViews(
    db: *Database,
    arena: *ast.AstArena,
    views: *std.ArrayList(View),
    entry_kind: catalog.Catalog.EntryKind,
    kind: Kind,
) EngineError!void {
    const gpa = arena.allocator();
    const entries = db.catalog.listEntries(gpa, entry_kind) catch |err|
        return Database.catalogError(err);
    for (entries) |entry| {
        const query = db.catalog.viewQuery(arena, entry.name) catch |err| switch (err) {
            error.InvalidSchemaData => null,
            else => return Database.catalogError(err),
        };
        try views.append(gpa, .{ .name = entry.name, .kind = kind, .query = query });
    }
}

/// All views, each behind the ones that it reads.
pub fn viewsInOrder(db: *Database, arena: *ast.AstArena) EngineError![]const View {
    const gpa = arena.allocator();
    var order: ViewOrder = .{ .all = try viewsOf(db, arena) };
    order.is_seen = try gpa.alloc(bool, order.all.len);
    @memset(order.is_seen, false);
    try order.found.ensureTotalCapacity(gpa, order.all.len);
    for (0..order.all.len) |place| order.add(place);
    return order.found.items;
}

const ViewOrder = struct {
    all: []const View,
    /// Views can read each other in a circle, although no query can use them then.
    is_seen: []bool = &.{},
    found: std.ArrayList(View) = .empty,

    fn add(self: *ViewOrder, place: usize) void {
        if (self.is_seen[place]) return;
        self.is_seen[place] = true;
        const view = &self.all[place];
        for (self.all, 0..) |*other, i| {
            if (!self.is_seen[i] and view.needs(other.name)) self.add(i);
        }
        self.found.appendAssumeCapacity(view.*);
    }
};

pub const others_depend = " because other objects depend on ";

/// Refuses to drop a part of a table that foreign keys need. `name` is the one in the statement,
/// `what` says what it names, and `needed` is what the foreign keys depend on.
pub fn refusePart(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    what: []const u8,
    needed: []const u8,
    others: []const foreign_key.Needing,
) EngineError {
    const err = db.fail(
        EngineError.DependentObjects,
        name,
        "cannot drop {s}" ++ others_depend ++ "it",
        .{what},
    );
    const reasons = try arena.alloc([]const u8, others.len);
    const text = "constraint {s} on table {s} depends on {s}";
    for (reasons, others) |*reason, other| {
        const args = .{ other.constraint, other.table, needed };
        reason.* = try std.fmt.allocPrint(arena, text, args);
    }
    try explain(db, arena, reasons);
    return err;
}

/// Says in the failure what depends on the object, a line for each.
pub fn explain(db: *Database, arena: Allocator, reasons: []const []const u8) Allocator.Error!void {
    // A failure has not much room.
    const len_max = 600;
    var text: std.ArrayList(u8) = .empty;
    for (reasons, 0..) |reason, i| {
        if (i > 0) try text.append(arena, '\n');
        if (text.items.len + reason.len > len_max) {
            try text.print(arena, "and {d} other objects", .{reasons.len - i});
            break;
        }
        try text.appendSlice(arena, reason);
    }
    db.detail.explain("{s}", .{text.items});
    db.detail.suggest("Use DROP ... CASCADE to drop the dependent objects too.", .{});
}

pub fn dropIndexes(db: *Database, arena: Allocator, stmt: *const ast.DropStmt) EngineError!void {
    for (stmt.names, 0..) |name, i| {
        if (hasName(stmt.names[0..i], name)) continue;
        _ = try dropped(db, name, .index, stmt.if_exists) orelse continue;
        try dropIndex(db, arena, name, stmt.cascade);
    }
}

fn dropIndex(db: *Database, arena: Allocator, name: []const u8, cascade: bool) EngineError!void {
    const found = (try db.findNamedIndex(name)).?;
    const table = &found.table;
    defer table.deinit(db.allocator);
    const index = found.index;
    if (table.constraintOf(index)) |constraint| {
        const text = "cannot drop index {s} because constraint {s} on table {s} requires it";
        const err = db.refuse("2BP01", name, text, .{ name, constraint.name, table.name });
        const hint = "You can drop constraint {s} on table {s} instead.";
        db.detail.suggest(hint, .{ constraint.name, table.name });
        return err;
    }
    if (index.parent.len > 0) {
        const own = schema.ownName(name);
        const parent = schema.ownName(index.parent);
        const text = "cannot drop index {s} because index {s} requires it";
        const err = db.refuse("2BP01", name, text, .{ own, parent });
        db.detail.suggest("You can drop index {s} instead.", .{parent});
        return err;
    }
    var altered = table.*;
    altered.indexes = try indexesBeside(arena, table.indexes, index);
    altered.idle_indexes = try indexesBeside(arena, table.idle_indexes, index);
    const needing = try foreign_key.needing(db, arena, &altered);
    if (needing.len > 0) {
        const what = try std.fmt.allocPrint(arena, "index {s}", .{name});
        if (!cascade) return refusePart(db, arena, name, what, what, needing);
        try constraint_mod.tellAll(db, arena, needing);
        try constraint_mod.dropAll(db, arena, needing);
        // The table can name itself.
        return dropIndex(db, arena, name, cascade);
    }
    db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
    const parts = try partition_define.partsOf(db, arena, table.name, index.index_name);
    for (parts) |part| {
        try partition_define.setIndexParent(db, arena, part.table, part.index, "");
        try dropIndex(db, arena, part.index, cascade);
    }
}

fn indexesBeside(
    arena: Allocator,
    indexes: []const catalog.IndexInfo,
    gone: *const catalog.IndexInfo,
) Allocator.Error![]const catalog.IndexInfo {
    var rest: std.ArrayList(catalog.IndexInfo) = .empty;
    for (indexes) |*index| if (index != gone) try rest.append(arena, index.*);
    return rest.items;
}

/// The name of an index that has none in its statement.
pub fn nameForIndex(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.CreateIndexStmt,
) EngineError![]const u8 {
    return madeIndexName(db, arena, stmt.table, try index_rule.namesOf(arena, stmt));
}

/// The name that PostgreSQL makes for an index of these columns, such as `orders_day_idx`, with the
/// schema of the table.
pub fn madeIndexName(
    db: *Database,
    arena: Allocator,
    table: []const u8,
    columns: []const []const u8,
) EngineError![]const u8 {
    const middle = try std.mem.join(arena, "_", columns);
    var number: usize = 0;
    while (true) : (number += 1) {
        const own_table = schema.ownName(table);
        const own = try constraint_mod.joinedName(arena, own_table, middle, "idx", number);
        const name = try schema.beside(arena, table, own);
        if (try kindOf(db, name) == null) return name;
    }
}

// ── TRUNCATE ──

/// The tables of the statement, and with CASCADE the ones whose foreign keys name them.
pub fn truncated(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.TruncateStmt,
) EngineError![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    for (stmt.names) |name| {
        if (hasName(names.items, name)) continue;
        try names.append(arena, name);
        const partitions = partition.leavesOf(&db.catalog, arena, name) catch |err|
            return Database.catalogError(err);
        for (partitions) |leaf| if (!hasName(names.items, leaf)) try names.append(arena, leaf);
    }
    if (!stmt.cascade) return names.items;
    var next: usize = 0;
    while (next < names.items.len) : (next += 1) {
        const all = try foreign_key.namingRowsOf(db, arena, names.items, names.items[next]);
        for (all) |child| if (!hasName(names.items, child)) try names.append(arena, child);
    }
    return names.items;
}

/// Tells the user which other tables a TRUNCATE ... CASCADE empties. `all` is from `truncated`.
pub fn tellTruncated(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.TruncateStmt,
    all: []const []const u8,
) EngineError!void {
    if (!stmt.cascade) return;
    var own = stmt.*;
    own.cascade = false;
    const named = try truncated(db, arena, &own);
    for (all[named.len..]) |name| {
        try notice.tell(db, "truncate cascades to table \"{s}\"", .{schema.ownName(name)});
    }
}

// ── ALTER ──

/// ALTER INDEX ... RENAME TO
pub fn renameIndex(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.AlterIndexStmt,
) EngineError!void {
    if (stmt.if_exists and try kindOf(db, stmt.name) == null) {
        return schema.tellMissing(db, "relation", stmt.name);
    }
    try checkNamed(db, stmt.name, .index);
    if (stmt.part) |part| return partition_attach.attachIndex(db, arena, stmt.name, part);
    const new_name = stmt.new_name orelse return;
    const found = (try db.findNamedIndex(stmt.name)).?;
    const table = &found.table;
    defer table.deinit(db.allocator);
    // The one in the statement can have other letters.
    const old_name = found.index.index_name;
    // A constraint has the name of its index.
    if (table.constraintOf(found.index)) |constraint| {
        const names: ast.NewName = .{
            .old_name = constraint.name,
            .new_name = schema.ownName(new_name),
        };
        return constraint_mod.rename(db, arena, table, &names);
    }
    if (try kindOf(db, new_name) != null) return db.tableExists(new_name);
    db.catalog.moveComment(old_name, new_name) catch |err|
        return Database.catalogError(err);
    try partition_define.renameIndex(db, arena, table.name, old_name, new_name);
    var altered = table.*;
    for ([_]*[]const catalog.IndexInfo{ &altered.indexes, &altered.idle_indexes }) |list| {
        const indexes = try arena.dupe(catalog.IndexInfo, list.*);
        for (indexes, list.*) |*index, *old| {
            if (old == found.index) index.index_name = new_name;
        }
        list.* = indexes;
    }
    db.catalog.replaceTable(&altered) catch |err| return Database.catalogError(err);
}

/// Of ALTER TABLE ... CLUSTER ON and REPLICA IDENTITY USING INDEX, which say how PostgreSQL shall
/// store and send the rows.
pub fn checkIndexOf(
    db: *Database,
    table: *const TableInfo,
    name: []const u8,
    is_unique: bool,
) EngineError!void {
    const index = for (table.indexes) |*index| {
        if (table.isNamedLike(index, name)) break index;
    } else {
        const text = "index \"{s}\" for table \"{s}\" does not exist";
        return db.refuse("42704", name, text, .{ name, schema.ownName(table.name) });
    };
    if (!is_unique or index.is_unique) return;
    const text = "cannot use non-unique index \"{s}\" as replica identity";
    return db.refuse("42809", name, text, .{name});
}

// ── COMMENT ON ──

pub fn comment(db: *Database, stmt: *const ast.CommentStmt) EngineError!void {
    const name = stmt.name;
    const text = stmt.text orelse "";
    const wanted: Kind = switch (stmt.kind) {
        .column => return commentOnColumn(db, name, stmt.column, text),
        .table => .table,
        .view => .view,
        .materialized_view => .@"materialized view",
        .index => .index,
        .sequence => .sequence,
        else => unreachable, // SAFETY: `comment.zig` has these.
    };
    try checkNamed(db, name, wanted);
    const index = if (wanted == .index) try db.findNamedIndex(name) else null;
    defer if (index) |found| found.table.deinit(db.allocator);
    const own_name = if (index) |found| found.index.index_name else name;
    db.catalog.setComment(own_name, "", text) catch |err| return Database.catalogError(err);
}

fn commentOnColumn(
    db: *Database,
    name: []const u8,
    column: []const u8,
    text: []const u8,
) EngineError!void {
    const composite = db.catalog.findComposite(name) catch |err| return Database.catalogError(err);
    if (composite) |own| {
        const place = own.indexOf(column) orelse return db.noColumn(name, column);
        return db.catalog.setComment(name, own.fields[place].name, text) catch |err|
            Database.catalogError(err);
    }
    if (try kindOf(db, name) == .view) return commentOnViewColumn(db, name, column, text);
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    const place = table.columnIndex(column) orelse return db.noColumn(name, column);
    db.catalog.setComment(name, table.columns[place].name, text) catch |err|
        return Database.catalogError(err);
}

fn commentOnViewColumn(
    db: *Database,
    name: []const u8,
    wanted: []const u8,
    text: []const u8,
) EngineError!void {
    var arena: ast.AstArena = .init(db.allocator);
    defer arena.deinit();
    const columns = typing.columnsOfView(&arena, db.typeSource(), name) catch |err|
        return db.typingError(err);
    const column = for (columns) |*column| {
        if (std.ascii.eqlIgnoreCase(column.name, wanted)) break column;
    } else return db.noColumn(name, wanted);
    db.catalog.setComment(name, column.name, text) catch |err| return Database.catalogError(err);
}

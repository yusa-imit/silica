//! A trigger for each row of a partitioned table works for its partitions too. They have no copies
//! of it: whoever writes to a partition looks at its parents. A partition can switch it off for
//! itself, which stands in the list of the partitions.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const partition = @import("partition.zig");
const Partition = partition.Partition;
const schema = @import("schema.zig");
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;

/// The trigger that a table has from one of its parents, or null. `gpa` is an arena.
pub fn inherited(
    db: *Database,
    gpa: Allocator,
    table: []const u8,
    name: []const u8,
) EngineError!?*const StoredTrigger {
    var above = try parentOf(db, gpa, table);
    while (above.len > 0) : (above = try parentOf(db, gpa, above)) {
        const found = db.catalog.findTrigger(gpa, above, name) catch |err|
            return Database.catalogError(err);
        if (found) |own| if (own.level == .row) return own;
    }
    return null;
}

/// Whether a table is `above`, or a partition of it at any depth. `gpa` is an arena.
pub fn isIn(
    db: *Database,
    gpa: Allocator,
    table: []const u8,
    above: []const u8,
) EngineError!bool {
    var name = table;
    while (name.len > 0) : (name = try parentOf(db, gpa, name)) {
        if (std.mem.eql(u8, name, above)) return true;
    }
    return false;
}

fn parentOf(db: *Database, gpa: Allocator, table: []const u8) EngineError![]const u8 {
    if (!(db.catalog.tableExists(table) catch |err| return Database.catalogError(err))) return "";
    const info = try db.openTable(table);
    defer info.deinit(db.allocator);
    return gpa.dupe(u8, info.parent);
}

/// Refuses a second trigger with a name. The first one can be of a parent, and for a trigger of
/// each row also of a partition.
pub fn checkName(
    db: *Database,
    gpa: Allocator,
    table: []const u8,
    name: []const u8,
    level: ast.TriggerLevel,
) EngineError!void {
    if (try inherited(db, gpa, table, name) != null) return isTaken(db, table, name);
    if (level == .row) try checkPartitions(db, gpa, table, name);
}

fn checkPartitions(
    db: *Database,
    gpa: Allocator,
    table: []const u8,
    name: []const u8,
) EngineError!void {
    for (try listOf(db, gpa, table)) |*own| {
        const found = db.catalog.findTrigger(gpa, own.name, name) catch |err|
            return Database.catalogError(err);
        if (found != null) return isTaken(db, own.name, name);
        if (own.is_divided) try checkPartitions(db, gpa, own.name, name);
    }
}

pub fn isTaken(db: *Database, table: []const u8, name: []const u8) EngineError {
    const text = "trigger \"{s}\" for relation \"{s}\" already exists";
    return db.refuse("42710", name, text, .{ name, schema.ownName(table) });
}

/// A table that becomes a partition can have no trigger with the name of one that it gets.
pub fn checkAttached(
    db: *Database,
    gpa: Allocator,
    parent: []const u8,
    table: []const u8,
) EngineError!void {
    const own = db.catalog.triggersOf(gpa, table) catch |err| return Database.catalogError(err);
    for (own) |trigger| {
        if (trigger.level != .row or trigger.transition.isEmpty()) continue;
        const text = "trigger \"{s}\" prevents table \"{s}\" from becoming a partition";
        const shown = .{ trigger.name, schema.ownName(table) };
        const refused = db.refuse("0A000", trigger.name, text, shown);
        const why = "ROW triggers with transition tables are not supported on partitions.";
        db.detail.explain(why, .{});
        return refused;
    }
    var above = parent;
    while (above.len > 0) : (above = try parentOf(db, gpa, above)) {
        const triggers = db.catalog.triggersOf(gpa, above) catch |err|
            return Database.catalogError(err);
        for (triggers) |trigger| {
            if (trigger.level != .row) continue;
            const found = db.catalog.findTrigger(gpa, table, trigger.name) catch |err|
                return Database.catalogError(err);
            if (found != null) return isTaken(db, table, trigger.name);
            try checkPartitions(db, gpa, table, trigger.name);
        }
    }
}

/// DROP TRIGGER of one that the table has from a parent.
pub fn refuseDrop(
    db: *Database,
    gpa: Allocator,
    table: []const u8,
    name: []const u8,
) EngineError {
    const own = schema.ownName(table);
    const parent = schema.ownName(try parentOf(db, gpa, table));
    const text = "cannot drop trigger {s} on table {s} because trigger {s} on table {s} " ++
        "requires it";
    const err = db.refuse("2BP01", name, text, .{ name, own, name, parent });
    db.detail.suggest("You can drop trigger {s} on table {s} instead.", .{ name, parent });
    return err;
}

/// ALTER TRIGGER ... RENAME of one that the table has from a parent.
pub fn refuseRename(
    db: *Database,
    gpa: Allocator,
    table: []const u8,
    name: []const u8,
) EngineError {
    const text = "cannot rename trigger \"{s}\" on table \"{s}\"";
    const parent = schema.ownName(try parentOf(db, gpa, table));
    const err = db.refuse("0A000", name, text, .{ name, schema.ownName(table) });
    const hint = "Rename the trigger on the partitioned table \"{s}\" instead.";
    db.detail.suggest(hint, .{parent});
    return err;
}

// ── ENABLE and DISABLE ──

/// Switches the triggers off or on that a partition has from its parents: the one with the name, or
/// all. False if there is none.
pub fn enable(
    db: *Database,
    gpa: Allocator,
    table: []const u8,
    name: ?[]const u8,
    is_enabled: bool,
) EngineError!bool {
    var names: std.ArrayList([]const u8) = .empty;
    var above = try parentOf(db, gpa, table);
    const parent = above;
    while (above.len > 0) : (above = try parentOf(db, gpa, above)) {
        const triggers = db.catalog.triggersOf(gpa, above) catch |err|
            return Database.catalogError(err);
        for (triggers) |trigger| {
            if (trigger.level != .row) continue;
            if (name) |wanted| if (!std.mem.eql(u8, wanted, trigger.name)) continue;
            try names.append(gpa, trigger.name);
        }
    }
    if (names.items.len == 0) return false;
    const partitions = try gpa.dupe(Partition, try listOf(db, gpa, parent));
    for (partitions) |*own| {
        if (!std.mem.eql(u8, own.name, table)) continue;
        own.silenced = try without(gpa, own.silenced, names.items);
        if (!is_enabled) {
            own.silenced = try std.mem.concat(gpa, []const u8, &.{ own.silenced, names.items });
        }
    }
    partition.store(&db.catalog, parent, partitions) catch |err|
        return Database.catalogError(err);
    return true;
}

/// Once a table switches a trigger on, all its partitions have it too.
pub fn enableBelow(
    db: *Database,
    gpa: Allocator,
    table: []const u8,
    names: []const []const u8,
) EngineError!void {
    const partitions = try gpa.dupe(Partition, try listOf(db, gpa, table));
    var is_changed = false;
    for (partitions) |*own| {
        const rest = try without(gpa, own.silenced, names);
        is_changed = is_changed or rest.len < own.silenced.len;
        own.silenced = rest;
        if (own.is_divided) try enableBelow(db, gpa, own.name, names);
    }
    if (!is_changed) return;
    partition.store(&db.catalog, table, partitions) catch |err| return Database.catalogError(err);
}

/// Partitions that have switched a trigger off know it by its name.
pub fn renameBelow(
    db: *Database,
    gpa: Allocator,
    table: []const u8,
    old_name: []const u8,
    new_name: []const u8,
) EngineError!void {
    const partitions = try gpa.dupe(Partition, try listOf(db, gpa, table));
    var is_changed = false;
    for (partitions) |*own| {
        if (own.is_divided) try renameBelow(db, gpa, own.name, old_name, new_name);
        const names = try gpa.dupe([]const u8, own.silenced);
        for (names) |*name| {
            if (!std.mem.eql(u8, name.*, old_name)) continue;
            name.* = new_name;
            is_changed = true;
        }
        own.silenced = names;
    }
    if (!is_changed) return;
    partition.store(&db.catalog, table, partitions) catch |err| return Database.catalogError(err);
}

fn without(
    gpa: Allocator,
    names: []const []const u8,
    gone: []const []const u8,
) Allocator.Error![]const []const u8 {
    var rest: std.ArrayList([]const u8) = .empty;
    for (names) |name| if (!has(gone, name)) try rest.append(gpa, name);
    return rest.items;
}

pub fn has(names: []const []const u8, wanted: []const u8) bool {
    for (names) |name| if (std.mem.eql(u8, name, wanted)) return true;
    return false;
}

/// The names of the triggers that a partition has switched off.
pub fn silencedIn(
    db: *Database,
    gpa: Allocator,
    parent: []const u8,
    name: []const u8,
) EngineError![]const []const u8 {
    for (try listOf(db, gpa, parent)) |*own| {
        if (std.mem.eql(u8, own.name, name)) return own.silenced;
    }
    return &.{};
}

fn listOf(db: *Database, gpa: Allocator, table: []const u8) EngineError![]const Partition {
    return partition.list(&db.catalog, gpa, table) catch |err| Database.catalogError(err);
}

//! CREATE TYPE ... AS ENUM, ALTER TYPE and DROP TYPE. `enumeration.zig` has the type itself. A
//! domain gets another name and goes in the same way, see `domain_type.zig`.
//!
//! A column has the name of its type, and so have the texts of the catalog, such as the query of a
//! view. PostgreSQL has a number there. So a type or a label that gets another name gets it there
//! too, and in every row.

const std = @import("std");
const Allocator = std.mem.Allocator;

const alter_table = @import("alter_table.zig");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const Composite = @import("composite.zig").Composite;
const composite_type = @import("composite_type.zig");
const constraint_mod = @import("constraint.zig");
const Database = @import("engine.zig").Database;
const default_privilege = @import("default_privilege.zig");
const dependents = @import("dependents.zig");
const EngineError = @import("engine.zig").EngineError;
const enumeration_mod = @import("enumeration.zig");
const extension = @import("extension.zig");
const Enumeration = enumeration_mod.Enumeration;
const Domain = @import("domain.zig").Domain;
const domain_type = @import("domain_type.zig");
const Expr = ast.Expr;
const Label = enumeration_mod.Label;
const dump = @import("dump.zig");
const hasName = @import("foreign_key.zig").hasTable;
const notice = @import("notice.zig");
const relation = @import("relation.zig");
const routine = @import("routine.zig");
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");
const stored_text = @import("stored_text.zig");
const type_literal = @import("type_literal.zig");
const TypeChange = @import("type_change.zig").TypeChange;
const Change = stored_text.Change;
const StoredText = stored_text.StoredText;

pub fn create(db: *Database, stmt: *const ast.CreateTypeStmt) EngineError!void {
    if (stmt.fields) |fields| return composite_type.create(db, stmt.name, fields);
    for (stmt.values, 0..) |label, i| {
        try checkLabel(db, label);
        for (stmt.values[0..i]) |other| if (std.mem.eql(u8, label, other)) {
            return db.refuse("42710", "", "enum label \"{s}\" used more than once", .{label});
        };
    }
    try checkNewName(db, stmt.name);
    db.catalog.createEnumType(stmt.name, stmt.values) catch |err|
        return Database.catalogError(err);
    try default_privilege.apply(db, &.{ .kind = .type, .name = stmt.name });
}

fn checkLabel(db: *Database, label: []const u8) EngineError!void {
    if (label.len <= enumeration_mod.label_len_max) return;
    const err = db.refuse("42602", "", "invalid enum label \"{s}\"", .{label});
    const detail = "Labels must be {d} bytes or less.";
    db.detail.explain(detail, .{enumeration_mod.label_len_max});
    return err;
}

/// A table and a view are types of their rows, so a type cannot have the name of one.
pub fn checkNewName(db: *Database, name: []const u8) EngineError!void {
    const found = try relation.kindOf(db, name);
    if (relation.hasRowType(found)) return nameTaken(db, name);
    return checkNoType(db, name);
}

/// Refuse the name for a new table or view, see `checkNewName`.
pub fn checkTableName(db: *Database, name: []const u8) EngineError!void {
    if (try relation.kindOf(db, name) == .@"composite type") return db.tableExists(name);
    return checkNoType(db, name);
}

fn checkNoType(db: *Database, name: []const u8) EngineError!void {
    if (try exists(db, name) or try isOfExtension(db, name)) return nameTaken(db, name);
}

fn isOfExtension(db: *Database, name: []const u8) EngineError!bool {
    const found = extension.findType(&db.catalog, name) catch |err|
        return Database.catalogError(err);
    return found != null;
}

/// Whether CREATE TYPE or CREATE DOMAIN has made a type with the name.
pub fn exists(db: *Database, name: []const u8) EngineError!bool {
    for ([_]catalog.Catalog.EntryKind{ .type, .domain, .composite }) |kind| {
        const is_there = db.catalog.hasEntry(kind, name) catch |err|
            return Database.catalogError(err);
        if (is_there) return true;
    }
    return false;
}

/// For a statement that names a type or a domain.
pub fn checkThere(db: *Database, name: []const u8, wanted: Kind) EngineError!void {
    const is_domain = db.catalog.domainExists(name) catch |err| return Database.catalogError(err);
    if (is_domain) return;
    if (!try exists(db, name)) return notFound(db, name);
    if (wanted == .domain) return domain_type.isNoDomain(db, name);
}

fn nameTaken(db: *Database, name: []const u8) EngineError {
    const text = "type \"{s}\" already exists";
    return db.failAs("42710", EngineError.TableAlreadyExists, name, text, .{name});
}

pub fn notFound(db: *Database, name: []const u8) EngineError {
    const text = "type \"{s}\" does not exist";
    return db.failAs("42704", EngineError.TableNotFound, name, text, .{name});
}

/// For a DROP of a type that an extension has made.
fn isNeeded(db: *Database, name: []const u8) EngineError {
    const own = schema.ownName(name);
    const text = "cannot drop type {s} because extension {s} requires it";
    const err = db.refuse("2BP01", name, text, .{ own, own });
    db.detail.suggest("You can drop extension {s} instead.", .{own});
    return err;
}

/// The type that a statement names.
fn open(db: *Database, name: []const u8) EngineError!*const Enumeration {
    const found = db.catalog.findEnumeration(name) catch |err| return Database.catalogError(err);
    if (found) |enumeration| return enumeration;
    const kind = try relation.kindOf(db, name);
    if (relation.hasRowType(kind) or try exists(db, name)) {
        return db.refuse("42809", name, "{s} is not an enum", .{name});
    }
    return notFound(db, name);
}

// ── ALTER TYPE ──

pub fn alter(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.AlterTypeStmt,
) EngineError!void {
    const composite = db.catalog.findComposite(stmt.name) catch |err|
        return Database.catalogError(err);
    if (composite) |own| return composite_type.alter(db, arena, own, stmt);
    const changes_fields = stmt.action == .change_fields or stmt.action == .rename_field;
    if (changes_fields and relation.hasRowType(try relation.kindOf(db, stmt.name))) {
        const text = "\"{s}\" is not a composite type";
        return db.refuse("42809", stmt.name, text, .{schema.ownName(stmt.name)});
    }
    const enumeration = try open(db, stmt.name);
    switch (stmt.action) {
        .add_value => |*new| {
            try checkLabel(db, new.label);
            if (enumeration.find(new.label) != null) {
                if (new.if_not_exists) {
                    const text = "enum label \"{s}\" already exists";
                    return notice.skip(db, "42710", text, .{new.label});
                }
                return labelTaken(db, new.label);
            }
            var index = enumeration.labels.len;
            if (new.beside) |beside| {
                const other = enumeration.indexOf(beside.label) orelse
                    return noLabel(db, beside.label);
                index = if (beside.is_before) other else other + 1;
            }
            try addLabel(db, arena, enumeration, index, new.label);
        },
        .rename_value => |*names| {
            const index = enumeration.indexOf(names.old_name) orelse
                return noLabel(db, names.old_name);
            try checkLabel(db, names.new_name);
            if (enumeration.find(names.new_name) != null) return labelTaken(db, names.new_name);
            const labels = try arena.allocator().dupe(Label, enumeration.labels);
            labels[index].text = names.new_name;
            const change: TypeChange = .{ .labels = .{ .old = enumeration, .new = labels } };
            try type_literal.change(db, arena, &change, names.old_name);
            try replaceLabels(db, arena, enumeration, labels);
        },
        .rename => |new_name| try rename(db, arena, enumeration.name, new_name),
        .move_to => |new_name| if (!std.mem.eql(u8, enumeration.name, new_name)) {
            try rename(db, arena, enumeration.name, new_name);
        },
        .change_fields, .rename_field => {
            const text = "type \"{s}\" is not a composite type";
            return db.refuse("42809", stmt.name, text, .{stmt.name});
        },
    }
}

fn labelTaken(db: *Database, label: []const u8) EngineError {
    return db.refuse("42710", "", "enum label \"{s}\" already exists", .{label});
}

fn noLabel(db: *Database, label: []const u8) EngineError {
    return db.refuse("22023", "", "\"{s}\" is not an existing enum label", .{label});
}

fn addLabel(
    db: *Database,
    arena: *ast.AstArena,
    enumeration: *const Enumeration,
    index: usize,
    text: []const u8,
) EngineError!void {
    const old = enumeration.labels;
    const place = enumeration_mod.placeBetween(old, index) orelse {
        // Only after some thirty labels in the same place.
        const spread = try arena.allocator().dupe(Label, old);
        for (spread, 0..) |*label, i| label.place = enumeration_mod.placeAt(i);
        try replaceLabels(db, arena, enumeration, spread);
        return addLabel(db, arena, try open(db, enumeration.name), index, text);
    };
    const labels = try std.mem.concat(arena.allocator(), Label, &.{
        old[0..index],
        &.{.{ .text = text, .place = place }},
        old[index..],
    });
    db.catalog.storeEnumType(enumeration.name, labels) catch |err|
        return Database.catalogError(err);
}

/// Gives the labels of a type other texts or places, also in the rows of all tables.
fn replaceLabels(
    db: *Database,
    arena: *ast.AstArena,
    enumeration: *const Enumeration,
    labels: []const Label,
) EngineError!void {
    const columns = try dependents.columnsOf(db, arena.allocator(), enumeration.name, .values);
    db.catalog.storeEnumType(enumeration.name, labels) catch |err|
        return Database.catalogError(err);
    const change: TypeChange = .{ .labels = .{ .old = enumeration, .new = labels } };
    try changeRows(db, arena, columns, &change);
}

/// Changes the values of a type in the rows of all tables that have a column with them.
pub fn changeRows(
    db: *Database,
    arena: *ast.AstArena,
    columns: []const dependents.UsingColumn,
    change: *const TypeChange,
) EngineError!void {
    for (columns, 0..) |column, i| {
        db.catalog.dropColumnStats(column.table, column.name) catch |err|
            return Database.catalogError(err);
        if (i > 0 and std.mem.eql(u8, columns[i - 1].table, column.table)) continue;
        const table = try db.openTable(column.table);
        defer table.deinit(db.allocator);
        try alter_table.changeOwnType(db, arena, &table, change);
    }
}

/// Gives a type or a domain another name, wherever it is named.
pub fn rename(
    db: *Database,
    arena: *ast.AstArena,
    old_name: []const u8,
    new_name: []const u8,
) EngineError!void {
    const gpa = arena.allocator();
    const is_composite = try relation.kindOf(db, old_name) == .@"composite type";
    if (is_composite and try relation.kindOf(db, new_name) != null) {
        return db.tableExists(new_name);
    }
    try checkNewName(db, new_name);
    const functions: routine.Renaming = try .of(db, arena, old_name, new_name);
    try renameInTexts(db, arena, old_name, new_name, .all);

    const columns = try dependents.columnsOf(db, gpa, old_name, .name);
    const domains = try dependents.domainsOf(db, gpa, old_name);
    const rows = try dependents.compositesOf(db, gpa, old_name);
    renameRecords(db, old_name, new_name, columns, domains, rows) catch |err|
        return Database.catalogError(err);
    try functions.finish(new_name);
}

/// Puts the new name of a type into the texts of the catalog that name it. An error if one of them
/// cannot change. See `routine.Renaming` for functions.
pub fn renameInTexts(
    db: *Database,
    arena: *ast.AstArena,
    old_name: []const u8,
    new_name: []const u8,
    texts: enum { all, without_views },
) EngineError!void {
    const gpa = arena.allocator();
    for (try dependents.allTexts(db, gpa)) |*text| {
        switch (text.owner) {
            .function => continue,
            .view, .materialized_view => if (texts == .without_views) continue,
            else => {},
        }
        const changes = try namesIn(db, arena, text, old_name, new_name);
        try dependents.replaceParts(db, gpa, text, changes);
    }
}

/// The text with the new name of a type. Null if it does not have the old one.
pub fn renamedIn(
    db: *Database,
    arena: *ast.AstArena,
    text: *const stored_text.StoredText,
    old_name: []const u8,
    new_name: []const u8,
) EngineError!?[]const u8 {
    const changes = try namesIn(db, arena, text, old_name, new_name);
    if (changes.len == 0) return null;
    return try stored_text.changed(arena.allocator(), text.sql, changes);
}

fn namesIn(
    db: *Database,
    arena: *ast.AstArena,
    text: *const stored_text.StoredText,
    old_name: []const u8,
    new_name: []const u8,
) EngineError![]Change {
    const gpa = arena.allocator();
    const shown = try std.fmt.allocPrint(gpa, "{f}", .{schema.shown(new_name)});
    const parsed = try stored_text.parse(&db.catalog, arena, text) orelse return &.{};
    var changes: std.ArrayList(Change) = .empty;
    for (parsed.parts.types.items) |part| {
        if (!std.mem.eql(u8, part.text, old_name)) continue;
        try changes.append(gpa, .{ .token = part.token, .text = shown });
    }
    return changes.items;
}

fn renameRecords(
    db: *Database,
    old_name: []const u8,
    new_name: []const u8,
    columns: []const dependents.UsingColumn,
    domains: []const *const Domain,
    rows: []const *const Composite,
) !void {
    const own = &db.catalog;
    try own.moveDescription(
        &.{ .kind = .type, .name = old_name },
        &.{ .kind = .type, .name = new_name },
    );
    if (try own.findEnumeration(old_name)) |old| {
        try own.storeEnumType(new_name, old.labels);
    } else if (try own.findComposite(old_name)) |old| {
        try own.storeComposite(new_name, old.fields);
        try own.moveColumnComments(old_name, new_name);
    } else {
        var domain = (try own.findDomain(old_name)).?.*;
        domain.name = new_name;
        try own.storeDomain(&domain);
        for (domain.checks) |*check| try own.moveDescription(
            &.{ .kind = .domain_check, .owner = old_name, .name = check.name },
            &.{ .kind = .domain_check, .owner = new_name, .name = check.name },
        );
    }
    var renamed: catalog.TypeModifier = .{};
    try own.addOwnType(&renamed, new_name);
    for (columns) |of| {
        const table = try own.getTable(of.table);
        defer table.deinit(db.allocator);
        var column = table.columns[table.columnIndex(of.name).?];
        column.modifier.setOwn(&renamed);
        try own.storeColumnEntries(of.table, &column);
    }
    for (domains) |of| {
        var domain = of.*;
        domain.base.modifier.setOwn(&renamed);
        try own.storeDomain(&domain);
    }
    for (rows) |of| {
        const fields = try db.allocator.dupe(Composite.Field, of.fields);
        defer db.allocator.free(fields);
        for (fields) |*field| {
            const is_it = std.mem.eql(u8, field.type.modifier.typeName(), old_name);
            if (is_it) field.type.modifier.setOwn(&renamed);
        }
        try own.storeComposite(of.name, fields);
    }
    try dropRecord(db, old_name);
}

fn dropRecord(db: *Database, name: []const u8) !void {
    if (try db.catalog.enumTypeExists(name)) return db.catalog.dropEnumType(name, false);
    if (try db.catalog.hasEntry(.composite, name)) return db.catalog.dropComposite(name);
    try db.catalog.dropDomain(name);
}

// ── DROP TYPE ──

pub const Kind = enum { type, domain };

/// DROP TYPE, which takes domains too, or DROP DOMAIN.
pub fn drop(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.DropStmt,
    wanted: Kind,
) EngineError!void {
    const gpa = arena.allocator();
    var names: std.ArrayList([]const u8) = .empty;
    for (stmt.names) |name| {
        const kind = try relation.kindOf(db, name);
        if (relation.hasRowType(kind)) {
            const text = "cannot drop type {s} because {t} {s} requires it";
            const err = db.refuse("2BP01", name, text, .{ name, kind.?, name });
            db.detail.suggest("You can drop {t} {s} instead.", .{ kind.?, name });
            return err;
        }
        if (try exists(db, name)) {
            const is_domain = db.catalog.domainExists(name) catch |err|
                return Database.catalogError(err);
            if (wanted == .domain and !is_domain) return domain_type.isNoDomain(db, name);
            if (!hasName(names.items, name)) try names.append(gpa, name);
        } else if (stmt.if_exists) {
            try schema.tellMissing(db, "type", name);
        } else return if (try isOfExtension(db, name)) isNeeded(db, name) else notFound(db, name);
    }

    var others: dependents.Dependents = .{ .db = db, .arena = arena };
    try others.types.appendSlice(gpa, names.items);
    for (names.items) |name| try others.addOfType(name);
    try others.dropOrRefuse("type", names.items, stmt.cascade);
    for (others.types.items) |name| {
        dropRecord(db, name) catch |err| return Database.catalogError(err);
    }
}

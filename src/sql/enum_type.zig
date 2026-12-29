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
const Relabeled = alter_table.Relabeled;
const rewrite = @import("rewrite.zig");
const schema = @import("schema.zig");
const stored_text = @import("stored_text.zig");
const Change = stored_text.Change;
const StoredText = stored_text.StoredText;

pub fn create(db: *Database, stmt: *const ast.CreateTypeStmt) EngineError!void {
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
    return checkTableName(db, name);
}

/// Refuse the name for a new table or view, see `checkNewName`.
pub fn checkTableName(db: *Database, name: []const u8) EngineError!void {
    if (try exists(db, name) or try isOfExtension(db, name)) return nameTaken(db, name);
}

fn isOfExtension(db: *Database, name: []const u8) EngineError!bool {
    const found = extension.findType(&db.catalog, name) catch |err|
        return Database.catalogError(err);
    return found != null;
}

/// Whether there is a type or a domain with the name.
pub fn exists(db: *Database, name: []const u8) EngineError!bool {
    const is_enum = db.catalog.enumTypeExists(name) catch |err| return Database.catalogError(err);
    return is_enum or
        db.catalog.domainExists(name) catch |err| return Database.catalogError(err);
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
            const relabeled: Relabeled = .{ .old = enumeration, .new = labels };
            try renameInTexts(db, arena, &relabeled, names.old_name);
            try replaceLabels(db, arena, enumeration, labels);
        },
        .rename => |new_name| try rename(db, arena, enumeration.name, new_name),
        .move_to => |new_name| if (!std.mem.eql(u8, enumeration.name, new_name)) {
            try rename(db, arena, enumeration.name, new_name);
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
    for (columns, 0..) |column, i| {
        db.catalog.dropColumnStats(column.table, column.name) catch |err|
            return Database.catalogError(err);
        if (i > 0 and std.mem.eql(u8, columns[i - 1].table, column.table)) continue;
        const table = try db.openTable(column.table);
        defer table.deinit(db.allocator);
        try alter_table.relabel(db, arena, &table, .{ .old = enumeration, .new = labels });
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
    try checkNewName(db, new_name);
    const shown = try std.fmt.allocPrint(gpa, "{f}", .{schema.shown(new_name)});
    for (try dependents.allTexts(db, gpa)) |*text| {
        const parsed = try stored_text.parse(&db.catalog, arena, text) orelse continue;
        var changes: std.ArrayList(Change) = .empty;
        for (parsed.parts.types.items) |part| {
            if (!std.mem.eql(u8, part.text, old_name)) continue;
            try changes.append(gpa, .{ .token = part.token, .text = shown });
        }
        try replaceParts(db, gpa, text, changes.items);
    }

    const columns = try dependents.columnsOf(db, gpa, old_name, .name);
    const domains = try dependents.domainsOf(db, gpa, old_name);
    renameRecords(db, old_name, new_name, columns, domains) catch |err|
        return Database.catalogError(err);
}

fn renameRecords(
    db: *Database,
    old_name: []const u8,
    new_name: []const u8,
    columns: []const dependents.UsingColumn,
    domains: []const *const Domain,
) !void {
    const own = &db.catalog;
    try own.moveDescription(
        &.{ .kind = .type, .name = old_name },
        &.{ .kind = .type, .name = new_name },
    );
    const enumeration = try own.findEnumeration(old_name);
    if (enumeration) |old| {
        try own.storeEnumType(new_name, old.labels);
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
        column.modifier.enumeration = renamed.enumeration;
        column.modifier.domain = renamed.domain;
        try own.storeColumnEntries(of.table, &column);
    }
    for (domains) |of| {
        var domain = of.*;
        domain.base.modifier.enumeration = renamed.enumeration;
        domain.base.modifier.domain = renamed.domain;
        try own.storeDomain(&domain);
    }
    try dropRecord(db, old_name);
}

fn dropRecord(db: *Database, name: []const u8) !void {
    if (try db.catalog.enumTypeExists(name)) return db.catalog.dropEnumType(name, false);
    try db.catalog.dropDomain(name);
}

fn replaceParts(
    db: *Database,
    arena: Allocator,
    text: *const StoredText,
    changes: []Change,
) EngineError!void {
    if (changes.len == 0) return;
    switch (text.owner) {
        .policy, .trigger, .function => {
            const why = "{f} has the old name in its text, so it has to be dropped first";
            return db.refuse("2BP01", "", why, .{text.owner});
        },
        else => {},
    }
    const sql = try stored_text.changed(arena, text.sql, changes);
    stored_text.replace(&db.catalog, arena, text.owner, sql) catch |err|
        return Database.catalogError(err);
}

/// Writes the new name of a label into the texts that have the old one as a value of the enum.
fn renameInTexts(
    db: *Database,
    arena: *ast.AstArena,
    relabeled: *const Relabeled,
    old_label: []const u8,
) EngineError!void {
    const gpa = arena.allocator();
    for (try dependents.allTexts(db, gpa)) |*text| {
        const parsed = try stored_text.parse(&db.catalog, arena, text) orelse continue;
        var changes: std.ArrayList(Change) = .empty;
        switch (text.owner) {
            // Their expressions read more than one row, so nobody looks at the types here.
            .policy, .trigger, .function => for (parsed.parts.literals.items) |part| {
                if (!std.mem.eql(u8, part.text, old_label)) continue;
                try changes.append(gpa, .{ .token = part.token, .text = "" });
            },
            else => {
                var found_values: std.ArrayList(Finder.Found) = .empty;
                var is_out_of_memory = false;
                try findValues(db, arena, text, &parsed, .{
                    .arena = gpa,
                    .relabeled = relabeled,
                    .found = &found_values,
                    .is_out_of_memory = &is_out_of_memory,
                });
                for (found_values.items) |found| for (parsed.parts.literals.items) |part| {
                    const is_same = part.text.ptr == found.old.ptr and
                        part.text.len == found.old.len;
                    if (!is_same) continue;
                    const new = try dump.quotedText(gpa, found.new);
                    try changes.append(gpa, .{ .token = part.token, .text = new });
                };
            },
        }
        try replaceParts(db, gpa, text, changes.items);
    }
}

/// Looks for texts that become values of the enum, once the types of a stored text are known.
fn findValues(
    db: *Database,
    arena: *ast.AstArena,
    text: *const StoredText,
    parsed: *const stored_text.Parsed,
    finder: Finder,
) EngineError!void {
    switch (text.owner) {
        .view, .materialized_view => for (parsed.root.stmts) |stmt| {
            const query: ast.Stmt = switch (stmt) {
                .create_view => |view| .{ .select = view.select },
                else => stmt,
            };
            // Nobody can read a view of tables that are not there any more.
            const typed = db.typedStatement(arena, query) catch |err| switch (err) {
                error.OutOfMemory => return err,
                else => return,
            };
            _ = rewrite.any(finder, ast.Stmt, typed);
        },
        .domain_default, .domain_check => {
            const name = text.owner.domainName().?;
            const found = db.catalog.findDomain(name) catch |err|
                return Database.catalogError(err);
            const base = found.?.base;
            const columns = [_]catalog.ColumnInfo{domain_type.valueColumn(base)};
            const table = domain_type.tableOf(&columns);
            var typed = try db.typedRowExpr(arena, &table, &.{}, parsed.root.expr);
            if (text.owner == .domain_default) typed = try castTo(arena, typed, base);
            _ = rewrite.any(finder, *const Expr, typed);
        },
        inline .default, .generated, .check, .index => |of| {
            const table = try db.openTable(of.table);
            defer table.deinit(db.allocator);
            var typed = try db.typedRowExpr(arena, &table, &.{}, parsed.root.expr);
            if (text.owner == .default or text.owner == .generated) {
                const column = &table.columns[table.columnIndex(of.name).?];
                typed = try castTo(arena, typed, .ofColumn(column));
            }
            _ = rewrite.any(finder, *const Expr, typed);
        },
        .policy, .trigger, .function => unreachable,
    }
    if (finder.is_out_of_memory.*) return EngineError.OutOfMemory;
}

/// The value of a DEFAULT, if the type has an enumeration.
fn castTo(
    arena: *ast.AstArena,
    expr: *const Expr,
    target: cast.Target,
) Allocator.Error!*const Expr {
    if (target.modifier.enumeration == null) return expr;
    const type_name = target.toAst().?;
    return arena.create(Expr, .{ .cast = .{
        .expr = expr,
        .target_type = type_name.data_type,
        .modifier = type_name.modifier,
    } });
}

/// Collects the texts under a CAST to the enum or to an array of it.
const Finder = struct {
    arena: Allocator,
    relabeled: *const Relabeled,
    found: *std.ArrayList(Found),
    is_out_of_memory: *bool,

    const Found = struct { old: []const u8, new: []const u8 };

    pub const enters_queries = true;

    pub fn holds(self: Finder, expr: *const Expr) ?bool {
        if (expr.* != .cast) return null;
        const conversion = &expr.cast;
        const enumeration = conversion.modifier.enumeration orelse return null;
        if (!std.mem.eql(u8, enumeration.name, self.relabeled.old.name)) return null;
        const inner = rewrite.bare(conversion.expr);
        if (inner.* != .string_literal) return null;
        const target: cast.Target = .fromAst(conversion.target_type, conversion.modifier);
        self.add(inner.string_literal, target) catch {
            self.is_out_of_memory.* = true;
        };
        return null;
    }

    fn add(self: Finder, text: []const u8, target: cast.Target) Allocator.Error!void {
        const old = cast.cast(self.arena, .{ .text = text }, target, .explicit) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory; // It was no value before.
        };
        const new = try self.relabeled.value(self.arena, old);
        const new_text = try cast.format(self.arena, new);
        try self.found.append(self.arena, .{ .old = text, .new = new_text });
    }
};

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

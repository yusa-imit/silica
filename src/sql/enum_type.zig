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
const column_names = @import("column_names.zig");
const constraint_mod = @import("constraint.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const enumeration_mod = @import("enumeration.zig");
const Enumeration = enumeration_mod.Enumeration;
const Domain = @import("domain.zig").Domain;
const domain_type = @import("domain_type.zig");
const Expr = ast.Expr;
const Label = enumeration_mod.Label;
const dump = @import("dump.zig");
const hasName = @import("foreign_key.zig").hasTable;
const relation = @import("relation.zig");
const others_depend = relation.others_depend;
const Relabeled = alter_table.Relabeled;
const rewrite = @import("rewrite.zig");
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
    if (found == .table or found == .view or try exists(db, name)) return nameTaken(db, name);
}

/// Refuse the name for a new table or view, see `checkNewName`.
pub fn checkTableName(db: *Database, name: []const u8) EngineError!void {
    if (try exists(db, name)) return nameTaken(db, name);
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

/// The type that a statement names.
fn open(db: *Database, name: []const u8) EngineError!*const Enumeration {
    const found = db.catalog.findEnumeration(name) catch |err| return Database.catalogError(err);
    if (found) |enumeration| return enumeration;
    const kind = try relation.kindOf(db, name);
    if (kind == .table or kind == .view or try exists(db, name)) {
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
                if (new.if_not_exists) return;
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
    const columns = try columnsOf(db, arena.allocator(), enumeration.name, .values);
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

const UsingColumn = struct { table: []const u8, name: []const u8, is_array: bool };

/// What a column has of a type.
const Part = enum {
    /// It was made with the name of the type.
    name,
    /// Its values are labels of the enumeration, also by way of a domain.
    values,
};

/// The columns of a type, those of one table after each other.
fn columnsOf(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    part: Part,
) EngineError![]const UsingColumn {
    var columns: std.ArrayList(UsingColumn) = .empty;
    const tables = db.catalog.listTables(arena) catch |err| return Database.catalogError(err);
    for (tables) |table_name| {
        const table = db.catalog.getTable(table_name) catch |err| switch (err) {
            error.InvalidSchemaData => continue, // Nobody can read a damaged table.
            else => return Database.catalogError(err),
        };
        defer table.deinit(db.allocator);
        for (table.columns) |*column| {
            const own = switch (part) {
                .name => column.modifier.typeName(),
                .values => if (column.modifier.enumeration) |found| found.name else "",
            };
            if (!std.mem.eql(u8, own, name)) continue;
            try columns.append(arena, .{
                .table = table_name,
                .name = try arena.dupe(u8, column.name),
                .is_array = column.column_type == .array,
            });
        }
    }
    return columns.items;
}

/// The domains whose base is the type with the name.
fn domainsOf(
    db: *Database,
    arena: Allocator,
    name: []const u8,
) EngineError![]const *const Domain {
    var domains: std.ArrayList(*const Domain) = .empty;
    const entries = db.catalog.listEntries(arena, .domain) catch |err|
        return Database.catalogError(err);
    for (entries) |entry| {
        const found = db.catalog.findDomain(entry.name) catch |err| switch (err) {
            error.InvalidSchemaData => continue,
            else => return Database.catalogError(err),
        };
        const domain = found orelse continue;
        if (!std.mem.eql(u8, domain.base.modifier.typeName(), name)) continue;
        try domains.append(arena, domain);
    }
    return domains.items;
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
    const quoted = try column_names.quoted(gpa, new_name);
    for (try allTexts(db, gpa)) |*text| {
        const parsed = try stored_text.parse(&db.catalog, arena, text) orelse continue;
        var changes: std.ArrayList(Change) = .empty;
        for (parsed.parts.types.items) |part| {
            if (!std.mem.eql(u8, part.text, old_name)) continue;
            try changes.append(gpa, .{ .token = part.token, .text = quoted });
        }
        try replaceParts(db, gpa, text, changes.items);
    }

    const columns = try columnsOf(db, gpa, old_name, .name);
    const domains = try domainsOf(db, gpa, old_name);
    renameRecords(db, old_name, new_name, columns, domains) catch |err|
        return Database.catalogError(err);
}

fn renameRecords(
    db: *Database,
    old_name: []const u8,
    new_name: []const u8,
    columns: []const UsingColumn,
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

fn allTexts(db: *Database, arena: Allocator) EngineError![]const StoredText {
    return stored_text.all(&db.catalog, arena) catch |err| Database.catalogError(err);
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
    for (try allTexts(db, gpa)) |*text| {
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
        .view => for (parsed.root.stmts) |stmt| {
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
        if (kind == .table or kind == .view) {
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
        } else if (!stmt.if_exists) return notFound(db, name);
    }

    var uses: Uses = .{ .db = db, .arena = arena };
    try uses.types.appendSlice(gpa, names.items);
    for (names.items) |name| try uses.add(name);
    if (uses.reasons.items.len > 0) {
        if (!stmt.cascade) return uses.refuse(names.items);
        try uses.drop();
    }
    for (uses.types.items) |name| {
        dropRecord(db, name) catch |err| return Database.catalogError(err);
    }
}

/// What needs the types that a DROP removes.
const Uses = struct {
    db: *Database,
    arena: *ast.AstArena,
    /// The types themselves, and the domains that are made of them.
    types: std.ArrayList([]const u8) = .empty,
    columns: std.ArrayList(UsingColumn) = .empty,
    texts: std.ArrayList(stored_text.Owner) = .empty,
    reasons: std.ArrayList([]const u8) = .empty,

    fn add(self: *Uses, name: []const u8) EngineError!void {
        const gpa = self.arena.allocator();
        for (try domainsOf(self.db, gpa, name)) |domain| try self.addDomain(domain.name, name);
        for (try columnsOf(self.db, gpa, name, .name)) |column| {
            try self.columns.append(gpa, column);
            const text = "column {s} of table {s} depends on type {s}{s}";
            const suffix = if (column.is_array) "[]" else "";
            const args = .{ column.name, column.table, name, suffix };
            try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, text, args));
        }
        for (try allTexts(self.db, gpa)) |*text| {
            const parsed = try stored_text.parse(&self.db.catalog, self.arena, text) orelse
                continue;
            const names_it = for (parsed.parts.types.items) |part| {
                if (std.mem.eql(u8, part.text, name)) break true;
            } else false;
            if (!names_it) continue;
            if (text.owner == .domain_default) {
                try self.addDomain(text.owner.domain_default, name);
                continue;
            }
            if (text.owner.domainName()) |own| if (hasName(self.types.items, own)) continue;
            try self.texts.append(gpa, text.owner);
            const reason = "{f} depends on type {s}";
            const args = .{ text.owner, name };
            try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, reason, args));
        }
    }

    /// A domain that needs the type with the name.
    fn addDomain(self: *Uses, domain: []const u8, name: []const u8) EngineError!void {
        if (hasName(self.types.items, domain)) return;
        const gpa = self.arena.allocator();
        try self.types.append(gpa, domain);
        const reason = "type {s} depends on type {s}";
        try self.reasons.append(gpa, try std.fmt.allocPrint(gpa, reason, .{ domain, name }));
        try self.add(domain);
    }

    fn refuse(self: *Uses, names: []const []const u8) EngineError {
        const db = self.db;
        const code = EngineError.DependentObjects;
        const err = if (names.len == 1)
            db.fail(code, names[0], "cannot drop type {s}" ++ others_depend ++ "it", .{names[0]})
        else
            db.fail(code, "", "cannot drop desired object(s)" ++ others_depend ++ "them", .{});
        try relation.explain(db, self.arena.allocator(), self.reasons.items);
        return err;
    }

    fn drop(self: *Uses) EngineError!void {
        const db = self.db;
        const gpa = self.arena.allocator();
        const views = db.catalog.listViews(gpa) catch |err| return Database.catalogError(err);
        var working: std.ArrayList([]const u8) = .empty;
        for (views) |view| if (try self.canRead(view)) try working.append(gpa, view);

        var gone: std.ArrayList([]const u8) = .empty;
        for (self.texts.items) |owner| switch (owner) {
            .view => |name| if (!hasName(gone.items, name)) try gone.append(gpa, name),
            else => try self.dropOwner(owner),
        };
        try relation.dropViews(db, self.arena, gone.items);
        for (self.columns.items) |column| try self.dropColumn(column.table, column.name);

        // The views that read one of the columns.
        gone.clearRetainingCapacity();
        for (working.items) |view| {
            const is_there = db.catalog.viewExists(view) catch |err|
                return Database.catalogError(err);
            if (is_there and !try self.canRead(view)) try gone.append(gpa, view);
        }
        try relation.dropViews(db, self.arena, gone.items);
    }

    fn canRead(self: *Uses, view: []const u8) EngineError!bool {
        const query = self.db.catalog.viewQuery(self.arena, view) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else false;
        const stmt: ast.Stmt = .{ .select = (query orelse return false).* };
        _ = self.db.typedStatement(self.arena, stmt) catch |err|
            return if (err == error.OutOfMemory) err else false;
        return true;
    }

    fn dropColumn(self: *Uses, table_name: []const u8, name: []const u8) EngineError!void {
        const table = try self.db.openTable(table_name);
        defer table.deinit(self.db.allocator);
        const part: ast.DroppedPart = .{ .name = name, .if_exists = true, .cascade = true };
        try alter_table.dropColumn(self.db, self.arena, &table, &part);
    }

    fn dropOwner(self: *Uses, owner: stored_text.Owner) EngineError!void {
        const db = self.db;
        const gpa = self.arena.allocator();
        switch (owner) {
            .generated => |of| try self.dropColumn(of.table, of.name),
            .check => |of| {
                const table = try db.openTable(of.table);
                defer table.deinit(db.allocator);
                try constraint_mod.drop(db, gpa, &table, &.{ .name = of.name, .if_exists = true });
            },
            .index => |of| {
                const names = &[_][]const u8{of.name};
                try relation.dropIndexes(db, gpa, &.{ .names = names, .if_exists = true });
            },
            .default, .domain_check => {
                stored_text.replace(&db.catalog, gpa, owner, "") catch |err|
                    return Database.catalogError(err);
            },
            .domain_default => unreachable, // `add` has the domain itself.
            .policy => |of| db.catalog.dropPolicy(of.table, of.name, true) catch |err|
                return Database.catalogError(err),
            .trigger => |trigger| db.catalog.dropTrigger(trigger) catch |err|
                return Database.catalogError(err),
            .function => |name| db.catalog.dropFunction(name, true) catch |err|
                return Database.catalogError(err),
            .view => unreachable, // `drop` has the views together.
        }
    }
};

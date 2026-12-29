//! CREATE DOMAIN and ALTER DOMAIN, and what a value has to fulfil to be one of a domain.
//! `domain.zig` has the type itself, and `enum_type.zig` drops it and gives it another name.
//!
//! A column with a domain has the type of its values, and its modifier has the domain. So only two
//! places know domains: a CAST, and a new row of a table.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const Catalog = catalog.Catalog;
const ColumnInfo = catalog.ColumnInfo;
const constraint_mod = @import("constraint.zig");
const default_privilege = @import("default_privilege.zig");
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const domain_mod = @import("domain.zig");
const Check = domain_mod.Check;
const Domain = domain_mod.Domain;
const enum_type = @import("enum_type.zig");
const Expr = ast.Expr;
const schema = @import("schema.zig");
const stored_row = @import("stored_row.zig");
const stored_time = @import("stored_time.zig");
const table_rules = @import("table_rules.zig");
const TableInfo = catalog.TableInfo;
const Value = @import("executor.zig").Value;

// ── Values ──

/// The conditions of the domains that the running statement needs.
pub const Checks = struct {
    arena: ast.AstArena,
    known: std.AutoHashMapUnmanaged(*const Domain, []const Database.Check) = .empty,
    /// How many domains are asked, each by a condition of the one before.
    depth: u8 = 0,

    pub fn init(gpa: Allocator) Checks {
        return .{ .arena = .init(gpa) };
    }

    pub fn deinit(self: *Checks) void {
        self.arena.deinit();
    }

    /// The next statement can find other conditions, or other types in them.
    pub fn forget(self: *Checks) void {
        if (self.known.size == 0) return;
        self.known = .empty;
        _ = self.arena.arena.reset(.retain_capacity);
    }

    /// In the order of their names, which decides about the error.
    fn of(self: *Checks, db: *Database, domain: *const Domain) EngineError![]const Database.Check {
        const gpa = self.arena.allocator();
        const place = try self.known.getOrPut(gpa, domain);
        if (place.found_existing) return place.value_ptr.*;
        errdefer _ = self.known.remove(domain);
        const checks = try gpa.alloc(Database.Check, domain.checks.len);
        for (checks, domain.checks) |*to, *condition| {
            const expr = try conditionOf(db, &self.arena, domain.base, condition.sql);
            to.* = .{ .expr = expr, .name = condition.name };
        }
        std.mem.sort(Database.Check, checks, {}, isBefore);
        // The map can have moved: a condition with a type of its own asks for that one.
        try self.known.put(gpa, domain, checks);
        return checks;
    }

    fn isBefore(_: void, a: Database.Check, b: Database.Check) bool {
        return std.mem.lessThan(u8, a.name, b.name);
    }
};

const depth_max = 32;

/// Refuse a value that the domain does not have. It is one of its base already.
pub fn check(
    db: *Database,
    gpa: Allocator,
    domain: *const Domain,
    value: Value,
) EngineError!void {
    if (domain.takesAll()) return;
    if (value == .null_value) {
        var next: ?*const Domain = domain;
        while (next) |part| : (next = part.parent()) if (part.is_not_null) {
            const text = "domain {s} does not allow null values";
            return db.fail(EngineError.ConstraintViolation, "", text, .{domain.name});
        };
    }
    const checks = &db.domain_checks;
    if (checks.depth == depth_max) {
        const text = "the conditions of domain \"{s}\" need themselves";
        // An error that expressions have too, so that the text reaches the client.
        return db.failAs("54001", EngineError.InvalidArgument, "", text, .{domain.name});
    }
    checks.depth += 1;
    defer checks.depth -= 1;
    try checkParts(db, gpa, domain, domain, value);
}

/// The conditions of the base come first.
fn checkParts(
    db: *Database,
    gpa: Allocator,
    domain: *const Domain,
    part: *const Domain,
    value: Value,
) EngineError!void {
    if (part.parent()) |parent| try checkParts(db, gpa, domain, parent, value);
    for (try db.domain_checks.of(db, part)) |condition| {
        if (try isBroken(db, gpa, condition.expr, value)) {
            const text = "value for domain {s} violates check constraint \"{s}\"";
            const args = .{ domain.name, condition.name };
            const err = db.fail(EngineError.CheckConstraintViolation, "", text, args);
            db.detail.about(.{ .constraint = condition.name });
            return err;
        }
    }
}

/// Unknown is no violation.
fn isBroken(
    db: *Database,
    gpa: Allocator,
    condition: *const Expr,
    value: Value,
) EngineError!bool {
    const names = [_][]const u8{domain_mod.value_name};
    var values = [_]Value{value};
    const row = Database.borrowedRow(gpa, &names, &values);
    return try db.truthOf(gpa, condition, &row) == false;
}

/// The DEFAULT of a column, or of its domain. Empty if there is none.
pub fn defaultOf(column: *const ColumnInfo) []const u8 {
    if (column.default_expr.len > 0) return column.default_expr;
    if (column.flags.autoincrement or column.flags.is_generated) return "";
    const domain = column.modifier.domain orelse return "";
    return domain.default_sql;
}

/// A condition with the types of its parts.
fn conditionOf(
    db: *Database,
    arena: *ast.AstArena,
    base: cast.Target,
    sql: []const u8,
) EngineError!*const Expr {
    const columns = [_]ColumnInfo{valueColumn(base)};
    return db.storedExpr(arena, &tableOf(&columns), &.{}, sql);
}

/// What a condition reads: a row with nothing but the value.
pub fn valueColumn(base: cast.Target) ColumnInfo {
    const target = base.withoutDomain();
    return .{
        .name = domain_mod.value_name,
        .column_type = target.column_type,
        .modifier = target.modifier,
        .flags = .{},
    };
}

pub fn tableOf(columns: []const ColumnInfo) TableInfo {
    return .{ .name = "", .columns = columns, .constraints = &.{}, .data_root_page_id = 0 };
}

// ── CREATE DOMAIN ──

pub fn create(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CreateDomainStmt,
) EngineError!void {
    const gpa = arena.allocator();
    try enum_type.checkNewName(db, stmt.name);
    var domain: Domain = .{
        .name = stmt.name,
        .base = .fromAst(stmt.base.data_type, stmt.base.modifier),
    };
    if (domain.parent()) |parent| domain.default_sql = parent.default_sql;
    for (stmt.constraints) |*constraint| switch (constraint.rule) {
        .not_null => domain.is_not_null = true,
        .default => |default| {
            try checkDefault(db, arena, &domain, default.expr);
            domain.default_sql = default.sql;
        },
        .check => {
            const new = try newCheck(db, arena, &domain, constraint);
            domain.checks = try std.mem.concat(gpa, Check, &.{ domain.checks, &.{new} });
        },
        .primary_key, .unique, .foreign_key => unreachable, // The parser refuses them.
    };
    try store(db, &domain);
    try default_privilege.apply(db, &.{ .kind = .type, .name = stmt.name });
}

fn store(db: *Database, domain: *const Domain) EngineError!void {
    var arena: ast.AstArena = .init(db.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    const columns = try db.rowColumns(gpa, &tableOf(&.{valueColumn(domain.base)}), &.{});
    var settled = domain.*;
    settled.default_sql =
        try stored_time.settledExpr(db, &arena, columns, domain.default_sql, domain.base);
    const checks = try gpa.dupe(Check, domain.checks);
    for (checks) |*own| {
        const target: cast.Target = .{ .column_type = .boolean };
        own.sql = try stored_time.settledExpr(db, &arena, columns, own.sql, target);
    }
    settled.checks = checks;
    db.catalog.storeDomain(&settled) catch |err| return Database.catalogError(err);
}

/// The DEFAULT has to give a value of the base. Whether it is one of the domain shows when a
/// column gets it, as in PostgreSQL.
fn checkDefault(
    db: *Database,
    arena: *ast.AstArena,
    domain: *const Domain,
    default: *const Expr,
) EngineError!void {
    var column = valueColumn(domain.base);
    column.name = domain.name;
    _ = try table_rules.typedDefault(db, arena, &column, default);
}

fn newCheck(
    db: *Database,
    arena: *ast.AstArena,
    domain: *const Domain,
    constraint: *const ast.ColumnConstraint,
) EngineError!Check {
    const sql = constraint.rule.check.sql;
    const columns = [_]ColumnInfo{valueColumn(domain.base)};
    try table_rules.checkCondition(db, arena, &tableOf(&columns), sql);
    if (constraint.name) |name| if (domain.findCheck(name) != null) {
        return nameTaken(db, domain, name);
    };
    var number: usize = 0;
    const name = constraint.name orelse while (true) : (number += 1) {
        const name = try constraint_mod.joinedName(
            arena.allocator(),
            schema.ownName(domain.name),
            "",
            "check",
            number,
        );
        if (domain.findCheck(name) == null) break name;
    };
    return .{ .name = name, .sql = sql, .is_not_valid = constraint.flags.is_not_valid };
}

fn nameTaken(db: *Database, domain: *const Domain, name: []const u8) EngineError {
    const text = "constraint \"{s}\" for domain \"{s}\" already exists";
    return db.refuse("42710", name, text, .{ name, schema.ownName(domain.name) });
}

fn noCheck(db: *Database, domain: *const Domain, name: []const u8) EngineError {
    const text = "constraint \"{s}\" of domain \"{s}\" does not exist";
    return db.refuse("42704", name, text, .{ name, schema.ownName(domain.name) });
}

// ── ALTER DOMAIN ──

pub fn alter(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.AlterDomainStmt,
) EngineError!void {
    const gpa = arena.allocator();
    const domain = try open(db, stmt.name);
    var new = domain.*;
    switch (stmt.action) {
        .rename => |name| return enum_type.rename(db, arena, domain.name, name),
        .move_to => |name| {
            if (std.mem.eql(u8, domain.name, name)) return;
            return enum_type.rename(db, arena, domain.name, name);
        },
        .set_default => |given| {
            if (given) |default| try checkDefault(db, arena, domain, default.expr);
            new.default_sql = if (given) |default| default.sql else "";
        },
        .set_not_null => |is_not_null| {
            if (is_not_null and !domain.is_not_null) try checkColumns(db, arena, domain, null);
            new.is_not_null = is_not_null;
        },
        .add_constraint => |*constraint| if (constraint.rule == .not_null) {
            if (!domain.is_not_null) try checkColumns(db, arena, domain, null);
            new.is_not_null = true;
        } else {
            const added = try newCheck(db, arena, domain, constraint);
            if (!added.is_not_valid) try checkColumns(db, arena, domain, added.sql);
            new.checks = try std.mem.concat(gpa, Check, &.{ domain.checks, &.{added} });
        },
        .drop_constraint => |*dropped| {
            const index = domain.findCheck(dropped.name) orelse
                return if (!dropped.if_exists) noCheck(db, domain, dropped.name);
            const gone: Catalog.Described = .{
                .kind = .domain_check,
                .owner = domain.name,
                .name = dropped.name,
            };
            db.catalog.describe(&gone, "") catch |err| return Database.catalogError(err);
            const parts = .{ domain.checks[0..index], domain.checks[index + 1 ..] };
            new.checks = try std.mem.concat(gpa, Check, &parts);
        },
        .rename_constraint => |*names| {
            const index = domain.findCheck(names.old_name) orelse
                return noCheck(db, domain, names.old_name);
            if (domain.findCheck(names.new_name) != null) {
                return nameTaken(db, domain, names.new_name);
            }
            const checks = try gpa.dupe(Check, domain.checks);
            checks[index].name = names.new_name;
            db.catalog.moveDescription(
                &.{ .kind = .domain_check, .owner = domain.name, .name = names.old_name },
                &.{ .kind = .domain_check, .owner = domain.name, .name = names.new_name },
            ) catch |err| return Database.catalogError(err);
            new.checks = checks;
        },
        .validate_constraint => |name| {
            const index = domain.findCheck(name) orelse return noCheck(db, domain, name);
            const checks = try gpa.dupe(Check, domain.checks);
            if (checks[index].is_not_valid) {
                try checkColumns(db, arena, domain, checks[index].sql);
            }
            checks[index].is_not_valid = false;
            new.checks = checks;
        },
    }
    try store(db, &new);
}

/// The domain that a statement names.
pub fn open(db: *Database, name: []const u8) EngineError!*const Domain {
    const found = db.catalog.findDomain(name) catch |err| return Database.catalogError(err);
    if (found) |domain| return domain;
    if (try enum_type.exists(db, name)) return isNoDomain(db, name);
    return enum_type.notFound(db, name);
}

pub fn isNoDomain(db: *Database, name: []const u8) EngineError {
    return db.refuse("42809", name, "\"{s}\" is not a domain", .{name});
}

/// Refuse a new condition that a column of the domain breaks, or of one that is made of it. Without
/// a condition, that is NOT NULL.
fn checkColumns(
    db: *Database,
    arena: *ast.AstArena,
    domain: *const Domain,
    condition_sql: ?[]const u8,
) EngineError!void {
    const condition = if (condition_sql) |sql|
        try conditionOf(db, arena, domain.base, sql)
    else
        null;
    const tables = db.catalog.listTables(arena.allocator()) catch |err|
        return Database.catalogError(err);
    for (tables) |name| {
        const table = db.catalog.getTable(name) catch |err| switch (err) {
            error.InvalidSchemaData => continue, // Nobody can read a damaged table.
            else => return Database.catalogError(err),
        };
        defer table.deinit(db.allocator);
        for (table.columns, 0..) |*column, place| {
            const own = column.modifier.domain orelse continue;
            if (own.isOf(domain.name)) try checkColumn(db, &table, place, condition);
        }
    }
}

fn checkColumn(
    db: *Database,
    table: *const TableInfo,
    place: usize,
    condition: ?*const Expr,
) EngineError!void {
    const name = table.columns[place].name;
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    var scan: Database.RowScan = undefined;
    try scan.init(db, table);
    defer scan.deinit();
    while (try scan.next()) |stored| {
        _ = arena.reset(.retain_capacity);
        const value = stored.values[place];
        const expr = condition orelse {
            if (value == .null_value) return db.hasNull(table.name, name);
            continue;
        };
        if (!try isBroken(db, arena.allocator(), expr, value)) continue;
        const text = "column \"{s}\" of table \"{s}\" contains values that violate the new " ++
            "constraint";
        const args = .{ name, schema.ownName(table.name) };
        const err = db.fail(EngineError.CheckConstraintViolation, "", text, args);
        db.detail.about(.{ .table = table.name, .column = name });
        return err;
    }
}

pub fn drop(db: *Database, arena: *ast.AstArena, stmt: *const ast.DropStmt) EngineError!void {
    return enum_type.drop(db, arena, stmt, .domain);
}

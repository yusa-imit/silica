//! COMMENT ON for what is no relation: functions, types, constraints, triggers and policies.
//! `relation.zig` has the one for tables and the like.

const std = @import("std");

const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const Described = Catalog.Described;
const constraint_mod = @import("constraint.zig");
const domain_type = @import("domain_type.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const enum_type = @import("enum_type.zig");
const extension = @import("extension.zig");
const own_cast = @import("own_cast.zig");
const relation = @import("relation.zig");
const routine = @import("routine.zig");
const schema = @import("schema.zig");

pub fn execute(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.CommentStmt,
) EngineError!void {
    const name = stmt.name;
    const owner = stmt.owner;
    const described: Described = switch (stmt.kind) {
        .table, .column, .view, .materialized_view, .index, .sequence => {
            return relation.comment(db, stmt);
        },
        .function, .procedure, .aggregate, .routine => described: {
            const own = try routine.commented(db, arena.allocator(), stmt);
            break :described .{ .kind = .function, .name = own };
        },
        .type, .domain => described: {
            try enum_type.checkThere(db, name, if (stmt.kind == .domain) .domain else .type);
            break :described .{ .kind = .type, .name = name };
        },
        .schema => described: {
            try schema.checkThere(db, name);
            break :described .{ .kind = .schema, .name = name };
        },
        .extension => described: {
            _ = try extension.named(db, name);
            break :described .{ .kind = .extension, .name = name };
        },
        .cast => .{ .kind = .cast, .name = try own_cast.commented(db, arena, stmt) },
        .constraint => described: {
            const table = try db.openTable(owner);
            defer table.deinit(db.allocator);
            if (table.findConstraint(name) == null) {
                const text = "constraint \"{s}\" for table \"{s}\" does not exist";
                return db.refuse("42704", name, text, .{ name, schema.ownName(owner) });
            }
            break :described .{ .kind = .constraint, .owner = owner, .name = name };
        },
        .domain_constraint => described: {
            const domain = try domain_type.open(db, owner);
            if (domain.findCheck(name) == null) {
                const text = "constraint \"{s}\" for domain {s} does not exist";
                return db.refuse("42704", name, text, .{ name, schema.ownName(owner) });
            }
            break :described .{ .kind = .domain_check, .owner = owner, .name = name };
        },
        .trigger => described: {
            try relation.checkRelation(db, owner);
            const found = db.catalog.findTrigger(arena.allocator(), owner, name) catch |err|
                return Database.catalogError(err);
            if (found == null) {
                const text = "trigger \"{s}\" for table \"{s}\" does not exist";
                return db.refuse("42704", name, text, .{ name, owner });
            }
            break :described .{ .kind = .trigger, .owner = owner, .name = name };
        },
        .policy => described: {
            try relation.checkRelation(db, owner);
            const found = db.catalog.findPolicy(arena.allocator(), owner, name) catch |err|
                return Database.catalogError(err);
            if (found == null) {
                const text = "policy \"{s}\" for table \"{s}\" does not exist";
                return db.refuse("42704", name, text, .{ name, owner });
            }
            break :described .{ .kind = .policy, .owner = owner, .name = name };
        },
    };
    db.catalog.describe(&described, stmt.text orelse "") catch |err|
        return Database.catalogError(err);
}

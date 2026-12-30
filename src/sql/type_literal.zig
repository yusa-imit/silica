//! The literals of a type that CREATE TYPE has made, in the texts that the catalog keeps. ALTER
//! TYPE has to write them anew. PostgreSQL has the values there and not the texts.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const Database = @import("engine.zig").Database;
const dependents = @import("dependents.zig");
const domain_type = @import("domain_type.zig");
const dump = @import("dump.zig");
const EngineError = @import("engine.zig").EngineError;
const Expr = ast.Expr;
const instead_of = @import("instead_of.zig");
const rewrite = @import("rewrite.zig");
const stored_text = @import("stored_text.zig");
const text_style = @import("text_style.zig");
const Change = stored_text.Change;
const StoredText = stored_text.StoredText;
const TypeChange = @import("type_change.zig").TypeChange;

/// Writes the literals of the type anew in all texts of the catalog. `old_label` is the text of an
/// enum that is another one now.
pub fn change(
    db: *Database,
    arena: *ast.AstArena,
    how: *const TypeChange,
    old_label: ?[]const u8,
) EngineError!void {
    const gpa = arena.allocator();
    for (try dependents.allTexts(db, gpa)) |*text| {
        const parsed = try stored_text.parse(&db.catalog, arena, text) orelse continue;
        var changes: std.ArrayList(Change) = .empty;
        switch (text.owner) {
            // Their expressions read more than one row, so nobody looks at the types here.
            .policy, .trigger, .function => for (parsed.parts.literals.items) |part| {
                if (!std.mem.eql(u8, part.text, old_label orelse break)) continue;
                try changes.append(gpa, .{ .token = part.token, .text = "" });
            },
            else => {
                var found_values: std.ArrayList(Finder.Found) = .empty;
                var is_out_of_memory = false;
                try findValues(db, arena, text, &parsed, .{
                    .arena = gpa,
                    .how = how,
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
        try dependents.replaceParts(db, gpa, text, changes.items);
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
            if (text.owner == .domain_default) typed = try castTo(arena, typed, base, finder.how);
            _ = rewrite.any(finder, *const Expr, typed);
        },
        .view_default => |of| {
            var typed = try db.typedRowExpr(arena, &.{
                .name = "",
                .columns = &.{},
                .constraints = &.{},
            }, &.{}, parsed.root.expr);
            for (try instead_of.typesOf(db, arena, of.table)) |*column| {
                if (!std.mem.eql(u8, column.name, of.name)) continue;
                typed = try castTo(arena, typed, column.type, finder.how);
            }
            _ = rewrite.any(finder, *const Expr, typed);
        },
        inline .default, .generated, .check, .index => |of| {
            const table = try db.openTable(of.table);
            defer table.deinit(db.allocator);
            var typed = try db.typedRowExpr(arena, &table, &.{}, parsed.root.expr);
            if (text.owner == .default or text.owner == .generated) {
                const column = &table.columns[table.columnIndex(of.name).?];
                typed = try castTo(arena, typed, .ofColumn(column), finder.how);
            }
            _ = rewrite.any(finder, *const Expr, typed);
        },
        .partition_key => |of| {
            const table = try db.openTable(of.table);
            defer table.deinit(db.allocator);
            const typed = try db.typedRowExpr(arena, &table, &.{}, parsed.root.expr);
            _ = rewrite.any(finder, *const Expr, typed);
        },
        .policy, .trigger, .function => unreachable,
    }
    if (finder.is_out_of_memory.*) return EngineError.OutOfMemory;
}

/// The value of a DEFAULT, if the change is one of its type.
fn castTo(
    arena: *ast.AstArena,
    expr: *const Expr,
    target: cast.Target,
    how: *const TypeChange,
) Allocator.Error!*const Expr {
    if (!how.changes(target)) return expr;
    const type_name = target.toAst().?;
    return arena.create(Expr, .{ .cast = .{
        .expr = expr,
        .target_type = type_name.data_type,
        .modifier = type_name.modifier,
    } });
}

/// Collects the texts under a CAST to the type, or to one with it inside.
const Finder = struct {
    arena: Allocator,
    how: *const TypeChange,
    found: *std.ArrayList(Found),
    is_out_of_memory: *bool,

    const Found = struct { old: []const u8, new: []const u8 };

    pub const enters_queries = true;

    pub fn holds(self: Finder, expr: *const Expr) ?bool {
        if (expr.* != .cast) return null;
        const conversion = &expr.cast;
        const target: cast.Target = .fromAst(conversion.target_type, conversion.modifier);
        if (!self.how.changes(target)) return null;
        const inner = rewrite.bare(conversion.expr);
        if (inner.* != .string_literal) return null;
        self.add(inner.string_literal, target) catch {
            self.is_out_of_memory.* = true;
        };
        return null;
    }

    fn add(self: Finder, text: []const u8, target: cast.Target) Allocator.Error!void {
        const old = cast.cast(self.arena, .{ .text = text }, target, .explicit) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory; // It was no value before.
        };
        const new = try self.how.value(self.arena, target, old);
        const fixed: text_style.Fixed = .begin();
        defer fixed.end();
        const new_text = try cast.format(self.arena, new);
        try self.found.append(self.arena, .{ .old = text, .new = new_text });
    }
};

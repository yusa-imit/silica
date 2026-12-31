//! CREATE TYPE ... AS with the fields of a row, and ALTER TYPE of such a type. `composite.zig` has
//! the type itself.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const composite_mod = @import("composite.zig");
const Composite = composite_mod.Composite;
const Field = Composite.Field;
const Database = @import("engine.zig").Database;
const default_privilege = @import("default_privilege.zig");
const dependents = @import("dependents.zig");
const EngineError = @import("engine.zig").EngineError;
const enum_type = @import("enum_type.zig");
const notice = @import("notice.zig");
const relation = @import("relation.zig");
const schema = @import("schema.zig");
const stored_text = @import("stored_text.zig");
const type_literal = @import("type_literal.zig");
const TypeChange = @import("type_change.zig").TypeChange;

pub fn create(
    db: *Database,
    name: []const u8,
    given: []const ast.NamedType,
) EngineError!void {
    try enum_type.checkNewName(db, name);
    // PostgreSQL has a relation for the fields.
    if (try relation.kindOf(db, name) != null) return db.tableExists(name);
    const fields = try db.allocator.alloc(Field, given.len);
    defer db.allocator.free(fields);
    for (fields, given) |*field, *from| field.* = try fieldOf(db, from);
    db.catalog.storeComposite(name, fields) catch |err| return Database.catalogError(err);
    try default_privilege.apply(db, &.{ .kind = .type, .name = name });
}

fn fieldOf(db: *Database, given: *const ast.NamedType) EngineError!Field {
    if (given.type.modifier.domain) |domain| {
        const text = "fields of the domain \"{s}\" are not supported yet";
        return db.refuse("0A000", "", text, .{domain.name});
    }
    return .{ .name = given.name, .type = .fromAst(given.type.data_type, given.type.modifier) };
}

// ── ALTER TYPE ──

pub fn alter(
    db: *Database,
    arena: *ast.AstArena,
    composite: *const Composite,
    stmt: *const ast.AlterTypeStmt,
) EngineError!void {
    switch (stmt.action) {
        .change_fields => |changes| {
            var edit: Edit = try .of(arena.allocator(), composite);
            for (changes) |*change| try edit.make(db, arena, change);
            try edit.store(db, arena);
        },
        .rename_field => |*names| try renameField(db, arena, composite, names),
        .rename => |new_name| try enum_type.rename(db, arena, composite.name, new_name),
        .move_to => |new_name| if (!std.mem.eql(u8, composite.name, new_name)) {
            try enum_type.rename(db, arena, composite.name, new_name);
        },
        .add_value, .rename_value => {
            return db.refuse("42809", stmt.name, "{s} is not an enum", .{stmt.name});
        },
    }
}

/// DROP TYPE ... CASCADE of the type that a field has.
pub fn dropField(
    db: *Database,
    arena: *ast.AstArena,
    type_name: []const u8,
    name: []const u8,
) EngineError!void {
    const found = db.catalog.findComposite(type_name) catch |err|
        return Database.catalogError(err);
    var edit: Edit = try .of(arena.allocator(), found orelse return);
    try edit.make(db, arena, &.{ .drop = .{ .name = name, .if_exists = true, .cascade = true } });
    try edit.store(db, arena);
}

/// The fields as they are after a change.
const Edit = struct {
    composite: *const Composite,
    fields: std.ArrayList(Field) = .empty,
    /// Which one each field was. Null for a new one.
    sources: std.ArrayList(?u16) = .empty,

    fn of(gpa: Allocator, composite: *const Composite) Allocator.Error!Edit {
        var edit: Edit = .{ .composite = composite };
        try edit.fields.appendSlice(gpa, composite.fields);
        for (0..composite.fields.len) |i| try edit.sources.append(gpa, @intCast(i));
        return edit;
    }

    fn make(
        self: *Edit,
        db: *Database,
        arena: *ast.AstArena,
        change: *const ast.AlterTypeStmt.FieldChange,
    ) EngineError!void {
        const gpa = arena.allocator();
        const type_name = self.composite.name;
        switch (change.*) {
            .add => |*new| {
                if (self.indexOf(new.name) != null) return isThere(db, type_name, new.name);
                const field = try fieldOf(db, new);
                if (composite_mod.hasInside(field.type, type_name)) {
                    const text = "composite type {s} cannot be made a member of itself";
                    return db.refuse("42P16", "", text, .{type_name});
                }
                try self.fields.append(gpa, field);
                try self.sources.append(gpa, null);
            },
            .drop => |*dropped| {
                const text = "column \"{s}\" of relation \"{s}\" does not exist";
                const args = .{ dropped.name, schema.ownName(type_name) };
                const place = self.indexOf(dropped.name) orelse {
                    if (dropped.if_exists) return notice.skip(db, "00000", text, args);
                    return db.refuse("42703", dropped.name, text, args);
                };
                var others: dependents.Dependents = .{ .db = db, .arena = arena };
                try others.addUsesOf(type_name, dropped.name);
                const what = try std.fmt.allocPrint(gpa, "{s} of composite type {s}", .{
                    dropped.name, type_name,
                });
                try others.dropOrRefuse("column", &.{what}, dropped.cascade);
                db.catalog.setComment(type_name, dropped.name, "") catch |err|
                    return Database.catalogError(err);
                _ = self.fields.orderedRemove(place);
                _ = self.sources.orderedRemove(place);
            },
            .retype => |*new| {
                const place = self.indexOf(new.name) orelse
                    return isMissing(db, type_name, new.name);
                const columns = try dependents.columnsOf(db, gpa, type_name, .values);
                if (columns.len > 0) {
                    // As in PostgreSQL, the arrays come first.
                    const first = for (columns) |*column| {
                        if (column.is_array) break column;
                    } else &columns[0];
                    const text = "cannot alter type \"{s}\" because column \"{s}.{s}\" uses it";
                    const args = .{ type_name, first.table, first.name };
                    return db.refuse("0A000", type_name, text, args);
                }
                self.fields.items[place] = try fieldOf(db, new);
            },
        }
    }

    fn indexOf(self: *const Edit, name: []const u8) ?usize {
        for (self.fields.items, 0..) |*field, i| {
            if (std.mem.eql(u8, field.name, name)) return i;
        }
        return null;
    }

    fn typeChange(self: *const Edit, gpa: Allocator) Allocator.Error!TypeChange {
        return .{ .fields = .{
            .old = self.composite,
            .names = try composite_mod.namesOf(gpa, self.fields.items),
            .sources = self.sources.items,
        } };
    }

    /// Changes the type, and all values of it.
    fn store(self: *const Edit, db: *Database, arena: *ast.AstArena) EngineError!void {
        const change = try self.typeChange(arena.allocator());
        try type_literal.change(db, arena, &change, null);
        try self.storeFields(db, arena);
    }

    /// As `store`, for a change that no literal shows.
    fn storeFields(self: *const Edit, db: *Database, arena: *ast.AstArena) EngineError!void {
        const gpa = arena.allocator();
        const change = try self.typeChange(gpa);
        const name = self.composite.name;
        const columns = try dependents.columnsOf(db, gpa, name, .values);
        db.catalog.storeComposite(name, self.fields.items) catch |err|
            return Database.catalogError(err);
        try enum_type.changeRows(db, arena, columns, &change);
    }
};

fn isThere(db: *Database, type_name: []const u8, name: []const u8) EngineError {
    const text = "column \"{s}\" of relation \"{s}\" already exists";
    return db.refuse("42701", name, text, .{ name, schema.ownName(type_name) });
}

fn isMissing(db: *Database, type_name: []const u8, name: []const u8) EngineError {
    const text = "column \"{s}\" of relation \"{s}\" does not exist";
    return db.refuse("42703", name, text, .{ name, schema.ownName(type_name) });
}

fn renameField(
    db: *Database,
    arena: *ast.AstArena,
    composite: *const Composite,
    names: *const ast.NewName,
) EngineError!void {
    const place = composite.indexOf(names.old_name) orelse {
        const text = "column \"{s}\" does not exist";
        return db.refuse("42703", names.old_name, text, .{names.old_name});
    };
    if (composite.indexOf(names.new_name) != null) {
        return isThere(db, composite.name, names.new_name);
    }
    const gpa = arena.allocator();
    const texts = try dependents.allTexts(db, gpa);
    // One of them can read another one, so all are read before any changes.
    const changes = try gpa.alloc([]stored_text.Change, texts.len);
    for (changes, texts) |*to, *text| {
        to.* = try renamedParts(db, arena, text, composite.name, names);
    }
    for (changes, texts) |own, *text| try dependents.replaceParts(db, gpa, text, own);
    var edit: Edit = try .of(gpa, composite);
    edit.fields.items[place].name = names.new_name;
    try edit.storeFields(db, arena);
    moveComment(db, gpa, composite.name, names) catch |err| return Database.catalogError(err);
}

fn moveComment(
    db: *Database,
    gpa: Allocator,
    type_name: []const u8,
    names: *const ast.NewName,
) !void {
    const text = try db.catalog.getComment(gpa, type_name, names.old_name) orelse return;
    try db.catalog.setComment(type_name, names.old_name, "");
    try db.catalog.setComment(type_name, names.new_name, text);
}

/// What the new name of a field changes in a text. An output that had its name from the field keeps
/// it.
fn renamedParts(
    db: *Database,
    arena: *ast.AstArena,
    text: *const stored_text.StoredText,
    type_name: []const u8,
    names: *const ast.NewName,
) EngineError![]stored_text.Change {
    const gpa = arena.allocator();
    const reading = try dependents.Dependents.fieldsIn(db, arena, text, names.old_name) orelse
        return &.{};
    const new = try std.fmt.allocPrint(gpa, "{f}", .{schema.shown(names.new_name)});
    const kept = try std.fmt.allocPrint(gpa, " AS {f}", .{schema.shown(names.old_name)});
    var changes: std.ArrayList(stored_text.Change) = .empty;
    for (reading.fields) |*field| {
        if (!std.mem.eql(u8, field.of, type_name)) continue;
        if (!std.mem.eql(u8, field.name, names.old_name)) continue;
        for (reading.parsed.parts.columns.items) |part| {
            if (part.text.ptr == field.name.ptr) {
                try changes.append(gpa, .{ .token = part.token, .text = new });
            }
        }
        for (reading.parsed.parts.outputs.items) |*output| {
            if (ast.outputName(output.value).ptr != field.name.ptr) continue;
            var end = output.token;
            end.start += end.len;
            end.len = 0;
            try changes.append(gpa, .{ .token = end, .text = kept });
        }
    }
    return changes.items;
}

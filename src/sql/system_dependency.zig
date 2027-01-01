//! What needs what, for `pg_depend`: pg_dump writes the statements of a database in an order in
//! which each one finds what it names.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const Dependents = @import("dependents.zig").Dependents;
const extension = @import("extension.zig");
const overload = @import("overload.zig");
const own_cast = @import("own_cast.zig");
const sequence_text = @import("sequence_text.zig");
const stored_text = @import("stored_text.zig");
const StoredText = stored_text.StoredText;
const StoredTrigger = @import("stored_trigger.zig").StoredTrigger;
const system_catalog = @import("system_catalog.zig");
const Snapshot = system_catalog.Snapshot;
const system_operators = @import("system_operators.zig");
const Id = @import("system_tables.zig").Id;

/// An object by its table of the system and its number there.
pub const Object = struct { class: Id, number: u32 };

pub const Dependency = struct {
    object: Object,
    /// The column of `object`, or 0.
    column: usize = 0,
    needs: Object,
    /// The column of `needs`, or 0.
    needs_column: usize = 0,
    kind: Kind = .normal,

    pub const Kind = enum {
        normal,
        /// It goes with the other one, and can be dropped alone.
        automatic,
        /// A part of the other one, which goes with it.
        internal,
        /// The extension has made it.
        extension,
    };
};

/// Those that are not between a sequence or an index and its table. `arena` owns them.
pub fn list(snapshot: *Snapshot, arena: Allocator) ![]const Dependency {
    var all: List = .{ .snapshot = snapshot, .arena = arena };
    for (snapshot.relations.values()) |*relation| {
        const object: Object = .{ .class = .pg_class, .number = relation.number };
        switch (relation.kind) {
            .table => |table| {
                try all.addRowType(relation, object);
                if (table.isView()) {
                    const rule = try ruleOf(snapshot, relation.name);
                    try all.add(.{ .object = rule, .needs = object, .kind = .internal });
                }
                for (table.columns, 1..) |*column, place| {
                    try all.addType(object, place, .ofColumn(column));
                    if (column.isSerial()) try all.addSerial(table, column);
                }
            },
            .view => {
                try all.addRowType(relation, object);
                const rule = try ruleOf(snapshot, relation.name);
                try all.add(.{ .object = rule, .needs = object, .kind = .internal });
                if (try extension.ofView(&snapshot.catalog, relation.name)) |own| {
                    try all.addToExtension(object, own.name);
                }
            },
            .composite => |composite| {
                const itself: Object = .{ .class = .pg_type, .number = relation.row_type };
                try all.add(.{ .object = object, .needs = itself, .kind = .internal });
                for (composite.fields, 1..) |*field, place| {
                    try all.addType(object, place, field.type);
                }
            },
            .index, .sequence, .system, .system_view => {},
        }
    }
    for (snapshot.types.values()) |*own| {
        const object: Object = .{ .class = .pg_type, .number = own.number };
        switch (own.kind) {
            .domain => |domain| try all.addType(object, 0, domain.base),
            .of_extension => |brought| try all.addToExtension(object, brought.name),
            .enumeration, .row_of, .composite => {},
        }
    }
    for (snapshot.functions.values()) |*function| {
        const object: Object = .{ .class = .pg_proc, .number = function.number };
        for (function.info.declared) |*parameter| try all.addType(object, 0, parameter.type);
        switch (function.info.result.kind) {
            .value => |target| try all.addType(object, 0, target),
            .row => |table| if (snapshot.findRelation(table)) |relation| {
                const needs: Object = .{ .class = .pg_type, .number = relation.row_type };
                try all.add(.{ .object = object, .needs = needs });
            },
            .record, .nothing, .trigger => {},
        }
    }
    for (try own_cast.all(&snapshot.catalog, arena)) |own| try all.addCast(own);
    for (&system_operators.classes) |*class| {
        const name = class.extension orelse continue;
        if (!try snapshot.catalog.hasEntry(.extension, name)) continue;
        const itself: Object = .{ .class = .pg_opclass, .number = class.number };
        const family: Object = .{ .class = .pg_opfamily, .number = class.family_number };
        try all.addToExtension(itself, name);
        try all.addToExtension(family, name);
    }
    for (try snapshot.catalog.listTriggers(arena)) |trigger| try all.addTrigger(trigger);
    for (try stored_text.all(&snapshot.catalog, arena)) |*text| try all.addText(text);
    return all.found.keys();
}

/// The query of a view is a rule of it in PostgreSQL.
pub fn ruleOf(snapshot: *Snapshot, view: []const u8) Allocator.Error!Object {
    return .{ .class = .pg_rewrite, .number = try snapshot.numberFor("rule", view, "") };
}

const List = struct {
    snapshot: *Snapshot,
    arena: Allocator,
    found: std.AutoArrayHashMapUnmanaged(Dependency, void) = .empty,

    fn add(self: *List, dependency: Dependency) Allocator.Error!void {
        if (std.meta.eql(dependency.object, dependency.needs)) return;
        try self.found.put(self.arena, dependency, {});
    }

    fn addToExtension(self: *List, object: Object, name: []const u8) Allocator.Error!void {
        const number = try self.snapshot.numberFor("extension", name, "");
        const needs: Object = .{ .class = .pg_extension, .number = number };
        try self.add(.{ .object = object, .needs = needs, .kind = .extension });
    }

    /// The type of its rows is a part of a table.
    fn addRowType(
        self: *List,
        relation: *const system_catalog.Relation,
        table: Object,
    ) Allocator.Error!void {
        const itself: Object = .{ .class = .pg_type, .number = relation.row_type };
        try self.add(.{ .object = itself, .needs = table, .kind = .internal });
    }

    fn addType(
        self: *List,
        object: Object,
        column: usize,
        target: cast.Target,
    ) Allocator.Error!void {
        const own = self.snapshot.typeNumber(target);
        for (self.snapshot.types.values()) |*known| {
            if (own != known.number and own != known.array) continue;
            const needs: Object = .{ .class = .pg_type, .number = known.number };
            return self.add(.{ .object = object, .column = column, .needs = needs });
        }
    }

    fn addCast(self: *List, own: *const own_cast.Cast) !void {
        const entry = try own_cast.entryName(self.arena, own.source, own.target);
        const number = try self.snapshot.numberFor("cast", entry, "");
        const object: Object = .{ .class = .pg_cast, .number = number };
        try self.addType(object, 0, own.source);
        try self.addType(object, 0, own.target);
        if (own.function.len == 0) return;
        const function = try self.snapshot.numberFor("function", own.function, "");
        try self.add(.{ .object = object, .needs = .{ .class = .pg_proc, .number = function } });
    }

    fn addSerial(self: *List, table: anytype, column: anytype) !void {
        const snapshot = self.snapshot;
        const found = try @import("sequence.zig").peek(snapshot.db, self.arena, table, column);
        const counter = snapshot.findRelation(found.name) orelse return;
        const number = try snapshot.numberFor("default", table.name, column.name);
        const object: Object = .{ .class = .pg_attrdef, .number = number };
        const needs: Object = .{ .class = .pg_class, .number = counter.number };
        try self.add(.{ .object = object, .needs = needs });
        try self.addPartOf(object, table.name, column.name);
    }

    /// What goes when its table goes, or a column of it.
    fn addPartOf(self: *List, object: Object, table: []const u8, column: ?[]const u8) !void {
        const relation = self.snapshot.findRelation(table) orelse return;
        if (relation.kind != .table) return;
        const place = if (column) |name|
            (catalog.placeOf(relation.kind.table.columns, name) orelse return) + 1
        else
            0;
        const needs: Object = .{ .class = .pg_class, .number = relation.number };
        try self.add(.{
            .object = object,
            .needs = needs,
            .needs_column = place,
            .kind = .automatic,
        });
    }

    fn addTrigger(self: *List, trigger: *const StoredTrigger) !void {
        const number = try self.snapshot.numberFor("trigger", trigger.table, trigger.name);
        const object: Object = .{ .class = .pg_trigger, .number = number };
        try self.addPartOf(object, trigger.table, null);
        const call = switch (trigger.action) {
            .function => |call| call,
            .statements => return,
        };
        const function = self.snapshot.triggerFunction(call.name);
        try self.add(.{ .object = object, .needs = .{ .class = .pg_proc, .number = function } });
    }

    fn addText(self: *List, text: *const StoredText) !void {
        // The body of a function is a text in PostgreSQL too, which can name what comes later.
        if (text.owner == .function and !text.is_expression) return;
        const snapshot = self.snapshot;
        const object = try self.objectOf(&text.owner) orelse return;
        switch (text.owner) {
            .default, .generated, .view_default => |of| {
                try self.addPartOf(object, of.table, of.name);
            },
            .policy => |of| try self.addPartOf(object, of.table, null),
            else => {},
        }
        var tree: ast.AstArena = .init(self.arena);
        defer tree.deinit();
        const parsed = try stored_text.parse(&snapshot.catalog, &tree, text) orelse return;
        for (parsed.parts.types.items) |*part| {
            const number = snapshot.type_numbers.get(part.text) orelse row: {
                const relation = snapshot.findRelation(part.text) orelse continue;
                break :row relation.row_type;
            };
            const needs: Object = .{ .class = .pg_type, .number = number };
            try self.add(.{ .object = object, .needs = needs });
        }
        for (try self.functionsIn(&tree, text, &parsed)) |number| {
            const needs: Object = .{ .class = .pg_proc, .number = number };
            try self.add(.{ .object = object, .needs = needs });
        }
        for (parsed.parts.tables.items) |*part| {
            const relation = snapshot.findRelation(part.name) orelse continue;
            if (relation.kind == .system or relation.kind == .system_view) continue;
            if (!parsed.readsTable(part)) continue;
            const needs: Object = .{ .class = .pg_class, .number = relation.number };
            try self.add(.{ .object = object, .needs = needs });
        }
        if (parsed.parts.literals.items.len == 0) return;
        for (snapshot.relations.values()) |*relation| {
            if (relation.kind != .sequence) continue;
            if (!sequence_text.names(text.sql, relation.name)) continue;
            const needs: Object = .{ .class = .pg_class, .number = relation.number };
            try self.add(.{ .object = object, .needs = needs });
        }
    }

    /// The functions that a text calls.
    fn functionsIn(
        self: *List,
        tree: *ast.AstArena,
        text: *const StoredText,
        parsed: *const stored_text.Parsed,
    ) ![]const u32 {
        var numbers: std.ArrayList(u32) = .empty;
        var has_choice = false;
        for (parsed.parts.calls.items) |*part| {
            const count = numbers.items.len;
            for (self.snapshot.functions.values()) |*function| {
                if (!std.mem.eql(u8, overload.nameOf(function.info.name), part.text)) continue;
                try numbers.append(self.arena, function.number);
            }
            has_choice = has_choice or numbers.items.len > count + 1;
        }
        if (!has_choice) return numbers.items;
        // The types say which one of several functions a call means.
        numbers.clearRetainingCapacity();
        for (try Dependents.callsIn(self.snapshot.db, tree, text, parsed)) |*call| {
            for (self.snapshot.functions.values()) |*function| {
                if (!std.mem.eql(u8, function.info.name, call.function)) continue;
                try numbers.append(self.arena, function.number);
            }
        }
        return numbers.items;
    }

    fn objectOf(self: *List, owner: *const stored_text.Owner) !?Object {
        const snapshot = self.snapshot;
        return switch (owner.*) {
            .default, .generated, .view_default => |of| .{
                .class = .pg_attrdef,
                .number = try snapshot.numberFor("default", of.table, of.name),
            },
            .check => |of| .{
                .class = .pg_constraint,
                .number = try snapshot.numberFor("constraint", of.table, of.name),
            },
            .index => |of| for (snapshot.relations.values()) |*relation| {
                if (relation.kind != .index) continue;
                const index = relation.kind.index;
                if (!std.mem.eql(u8, index.table.name, of.table)) continue;
                if (!std.mem.eql(u8, index.info.index_name, of.name)) continue;
                break .{ .class = .pg_class, .number = relation.number };
            } else null,
            .partition_key => |of| .{
                .class = .pg_class,
                .number = (snapshot.findRelation(of.table) orelse return null).number,
            },
            .policy => |of| .{
                .class = .pg_policy,
                .number = try snapshot.numberFor("policy", of.table, of.name),
            },
            .view, .materialized_view => |name| try ruleOf(snapshot, name),
            .trigger => |trigger| .{
                .class = .pg_trigger,
                .number = try snapshot.numberFor("trigger", trigger.table, trigger.name),
            },
            .function => |name| .{
                .class = .pg_proc,
                .number = try snapshot.numberFor("function", name, ""),
            },
            .domain_default => |name| .{
                .class = .pg_type,
                .number = snapshot.type_numbers.get(name) orelse return null,
            },
            .domain_check => |of| .{
                .class = .pg_constraint,
                .number = try snapshot.numberFor("domain constraint", of.domain, of.name),
            },
        };
    }
};

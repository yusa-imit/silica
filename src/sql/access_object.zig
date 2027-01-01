//! What the user of a session needs before a statement makes, changes or drops an object: to own
//! it, or a privilege for the place where it is. The words are those of PostgreSQL.
//!
//! The statement itself looks whether the objects are there. So nothing is said here about one that
//! is not.

const std = @import("std");
const Allocator = std.mem.Allocator;

const access = @import("access.zig");
const Asker = access.Asker;
const access_role = @import("access_role.zig");
const ast = @import("ast.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const enum_type = @import("enum_type.zig");
const extension = @import("extension.zig");
const foreign_key = @import("foreign_key.zig");
const grant = @import("grant.zig");
const notice = @import("notice.zig");
const predefined_role = @import("predefined_role.zig");
const privilege = @import("privilege.zig");
const Kind = privilege.Kind;
const List = privilege.List;
const Place = privilege.Place;
const Privilege = privilege.Privilege;
const Set = privilege.Set;
const relation = @import("relation.zig");
const role = @import("role.zig");
const routine = @import("routine.zig");
const schema = @import("schema.zig");
const sequence = @import("sequence.zig");
const StoredFunction = @import("stored_function.zig").StoredFunction;
const temporary = @import("temporary.zig");

const own_database: Place = .{ .kind = .database, .name = privilege.own_name };

/// Those that read and change rows go through `access.checkRows`, and `grant.zig` looks what
/// somebody may give to others.
pub fn check(db: *Database, arena: Allocator, stmt: *const ast.Stmt) EngineError!void {
    const asker = try Asker.ofRole(db, db.catalog.user.current) orelse return;
    const own: Check = .{ .db = db, .arena = arena, .asker = &asker };
    switch (stmt.*) {
        .create_table => |*create| try own.createTable(create),
        .alter_table => |*alter| try own.alterTable(alter),
        .create_index => |*create| {
            try own.ownsRelation(create.table);
            if (try relation.kindOf(db, create.table) != null) try own.mayCreate(create.table);
        },
        .alter_index => |*alter| {
            try own.ownsRelation(alter.name);
            if (alter.new_name) |name| try own.mayCreate(name);
        },
        .create_view => |*create| {
            try own.mayCreate(create.name);
            if (create.or_replace) try own.ownsRelation(create.name);
        },
        .refresh => |*refresh| try own.ownsRelation(refresh.name),
        .drop_table, .drop_view, .drop_materialized_view, .drop_index => |*drop| {
            for (drop.names) |name| try own.mayDropRelation(name);
        },
        .create_sequence => |*create| try own.mayCreate(create.name),
        .alter_sequence => |*alter| {
            try own.ownsRelation(alter.name);
            switch (alter.change) {
                .options => {},
                .rename_to, .move_to => |name| try own.mayCreate(name),
            }
        },
        .drop_sequence => |*drop| for (drop.names) |name| try own.mayDropRelation(name),
        .truncate => |*truncate| try own.mayTruncate(truncate),
        .copy => |*copy| try own.mayCopy(copy),
        .reindex => |*reindex| switch (reindex.*) {
            .index, .table => |name| try own.ownsRelation(name),
            .schema => |name| try own.ownsSchema(name),
            .database => return access.notOwner(db, "database", privilege.own_name),
        },
        .create_type, .alter_type, .drop_type => try own.aboutType(stmt),
        .create_domain, .alter_domain, .drop_domain => try own.aboutType(stmt),
        .create_function, .alter_function, .drop_function => try own.aboutFunction(stmt),
        .do_block => try own.mayWriteIn("plpgsql"),
        .create_trigger, .alter_trigger, .drop_trigger => try own.aboutTrigger(stmt),
        .create_policy => |*create| try own.ownsRelation(create.table_name),
        .alter_policy => |*alter| try own.ownsRelation(alter.change.table_name),
        .drop_policy => |*drop| try own.ownsTableOf(drop.table_name),
        .schema => |*change| try own.aboutSchema(change),
        .cast => {}, // `own_cast.zig` looks who owns the types.
        .extension => |*change| try own.aboutExtension(change),
        .alter_owner => |*alter| try own.mayGiveAway(alter),
        .comment => |*comment| try own.mayComment(comment),
        .cluster => |*cluster| if (cluster.table) |name| try own.ownsRelation(name),
        // They look at each table by themselves.
        .vacuum, .analyze, .lock => {},
        .checkpoint => try own.mayCheckpoint(),
        .drop_database => {},
        .select, .insert, .update, .delete, .merge, .explain, .execute, .call => {},
        .declare_cursor, .fetch, .close_cursor, .prepare, .deallocate => {},
        .create_role, .alter_role, .drop_role, .grant_role => {
            try access_role.check(db, arena, &asker, stmt);
        },
        .owned, .default_privileges, .stored_setting => {
            try access_role.check(db, arena, &asker, stmt);
        },
        .grant => {},
        .set, .show, .reset, .discard, .transaction, .channel => {},
    }
}

const Check = struct {
    db: *Database,
    arena: Allocator,
    asker: *const Asker,

    fn has(self: *const Check, place: *const Place, wanted: Privilege) EngineError!bool {
        return self.asker.has(self.db, self.arena, place, wanted);
    }

    fn needs(self: *const Check, place: *const Place, wanted: Privilege) EngineError!void {
        if (!try self.has(place, wanted)) return access.denied(self.db, place);
    }

    /// Whether the user can make something with this name.
    fn mayCreate(self: *const Check, name: []const u8) EngineError!void {
        if (temporary.isName(name)) {
            if (try self.has(&own_database, .temporary)) return;
            const text = "permission denied to create temporary tables in database \"{s}\"";
            return access.refuse(self.db, "", text, .{privilege.own_name});
        }
        try self.needs(&.{ .kind = .schema, .name = schema.split(name).schema }, .create);
    }

    // ── Who owns what ──

    /// The kind of a relation that belongs to somebody else, or null.
    fn foreignKind(self: *const Check, name: []const u8) EngineError!?relation.Kind {
        const db = self.db;
        const kind = try relation.kindOf(db, name) orelse return null;
        const place: Place = switch (kind) {
            .table, .view, .@"materialized view" => .{ .kind = .table, .name = name },
            .sequence => .{ .kind = .sequence, .name = name },
            .@"composite type" => .{ .kind = .type, .name = name },
            .index => .{ .kind = .table, .name = try self.tableOfIndex(name) },
        };
        return if (try self.asker.owns(db, self.arena, &place)) null else kind;
    }

    fn tableOfIndex(self: *const Check, name: []const u8) EngineError![]const u8 {
        const found = (try self.db.findNamedIndex(name)).?;
        defer found.table.deinit(self.db.allocator);
        return self.arena.dupe(u8, found.table.name);
    }

    fn ownsRelation(self: *const Check, name: []const u8) EngineError!void {
        const kind = try self.foreignKind(name) orelse return;
        return access.notOwner(self.db, @tagName(kind), name);
    }

    /// The same for a part of a table, where PostgreSQL has another word.
    fn ownsTableOf(self: *const Check, name: []const u8) EngineError!void {
        if (try self.foreignKind(name) == null) return;
        return access.notOwner(self.db, "relation", name);
    }

    /// The owner of a schema can drop what is in it.
    fn ownsSchemaOf(self: *const Check, name: []const u8) EngineError!bool {
        const place: Place = .{ .kind = .schema, .name = schema.split(name).schema };
        return self.asker.owns(self.db, self.arena, &place);
    }

    fn mayDropRelation(self: *const Check, name: []const u8) EngineError!void {
        const kind = try self.foreignKind(name) orelse return;
        if (try self.ownsSchemaOf(name)) return;
        return access.notOwner(self.db, @tagName(kind), name);
    }

    fn owns(
        self: *const Check,
        kind: Kind,
        word: []const u8,
        name: []const u8,
    ) EngineError!void {
        const place: Place = .{ .kind = kind, .name = name };
        if (try self.asker.owns(self.db, self.arena, &place)) return;
        return access.notOwner(self.db, word, name);
    }

    fn ownsType(self: *const Check, name: []const u8) EngineError!void {
        if (try enum_type.exists(self.db, name)) try self.owns(.type, "type", name);
    }

    fn ownsSchema(self: *const Check, name: []const u8) EngineError!void {
        if (try schema.exists(self.db, name)) try self.owns(.schema, "schema", name);
    }

    fn ownsFunction(
        self: *const Check,
        kind: ast.RoutineKind,
        /// Those of the statement.
        name: []const u8,
        parameters: ?[]const ast.FunctionParam,
    ) EngineError!void {
        const function = try self.findFunction(kind, name, parameters) orelse return;
        try self.owns(.function, @tagName(kind), function.name);
    }

    fn findFunction(
        self: *const Check,
        kind: ast.RoutineKind,
        name: []const u8,
        parameters: ?[]const ast.FunctionParam,
    ) EngineError!?*const StoredFunction {
        return routine.findNamed(self.db, self.arena, kind, name, parameters);
    }

    // ── Tables ──

    fn createTable(self: *const Check, create: *const ast.CreateTableStmt) EngineError!void {
        try self.mayCreate(create.name);
        for (create.likes) |*like| {
            if (try relation.kindOf(self.db, like.table) == null) continue;
            try self.needs(&.{ .kind = .table, .name = like.table }, .select);
        }
        for (create.columns) |*column| try self.mayAddColumn(create.name, column);
        for (create.table_constraints) |*constraint| {
            if (constraint.rule != .foreign_key) continue;
            try self.mayReference(create.name, &constraint.rule.foreign_key.references);
        }
    }

    fn mayAddColumn(
        self: *const Check,
        table: []const u8,
        column: *const ast.ColumnDef,
    ) EngineError!void {
        try self.mayUse(&column.modifier);
        for (column.constraints) |*constraint| {
            if (constraint.rule != .foreign_key) continue;
            try self.mayReference(table, &constraint.rule.foreign_key);
        }
    }

    /// A foreign key keeps the rows that it names, and tells which ones are there.
    fn mayReference(
        self: *const Check,
        table: []const u8,
        references: *const ast.References,
    ) EngineError!void {
        const db = self.db;
        const name = references.table;
        const is_there = db.catalog.tableExists(name) catch |err|
            return Database.catalogError(err);
        if (std.mem.eql(u8, table, name) or !is_there) return;
        const info = try db.openTable(name);
        defer info.deinit(db.allocator);
        const given = references.columns;
        const columns = if (given.len > 0) given else info.primaryKey() orelse return;
        if (try self.asker.hasColumns(db, self.arena, name, columns, .references)) return;
        return access.denied(db, &.{ .kind = .table, .name = name });
    }

    fn mayUse(self: *const Check, modifier: *const ast.TypeModifier) EngineError!void {
        const name = if (modifier.domain) |domain|
            domain.name
        else if (modifier.enumeration) |own|
            own.name
        else if (modifier.composite) |own|
            own.name
        else
            return;
        if (try enum_type.exists(self.db, name)) {
            try self.needs(&.{ .kind = .type, .name = name }, .usage);
        }
    }

    fn alterTable(self: *const Check, alter: *const ast.AlterTableStmt) EngineError!void {
        const name = alter.table_name;
        if (try relation.kindOf(self.db, name) == null) return;
        try self.ownsRelation(name);
        for (alter.actions) |*action| switch (action.*) {
            .add_column => |*added| try self.mayAddColumn(name, &added.col_def),
            .add_constraint => |*constraint| if (constraint.rule == .foreign_key) {
                try self.mayReference(name, &constraint.rule.foreign_key.references);
            },
            .alter_column => |*change| if (change.action == .set_type) {
                try self.mayUse(&change.action.set_type.type_name.modifier);
            },
            .rename_to, .set_schema => |new_name| try self.mayCreate(new_name),
            .owner => |owner| try self.mayGiveTo(&.{ .kind = .table, .name = name }, owner),
            .drop_column, .drop_constraint, .validate_constraint, .alter_constraint => {},
            .row_security, .trigger, .no_change, .check_index, .set_view_options => {},
            .add_key, .rename_column, .rename_constraint => {},
            .attach_partition => |*own| try self.ownsRelation(own.name),
            .detach_partition => |*own| try self.ownsRelation(own.name),
        };
    }

    fn mayTruncate(self: *const Check, truncate: *const ast.TruncateStmt) EngineError!void {
        const db = self.db;
        for (truncate.names) |name| {
            const kind = try relation.kindOf(db, name) orelse return;
            if (kind == .table) try self.needs(&.{ .kind = .table, .name = name }, .truncate);
        }
        for (try relation.truncated(db, self.arena, truncate)) |name| {
            const is_named = foreign_key.hasTable(truncate.names, name);
            const is_allowed = !is_named and try self.isInsideOneOf(truncate.names, name);
            if (!is_allowed) try self.needs(&.{ .kind = .table, .name = name }, .truncate);
            if (!truncate.restarts_identity) continue;
            for (try sequence.namesOf(db, self.arena, name)) |linked| {
                try self.ownsRelation(linked);
            }
        }
    }

    /// Whether a table is a partition of one of the others, or of a partition of them.
    fn isInsideOneOf(
        self: *const Check,
        names: []const []const u8,
        table: []const u8,
    ) EngineError!bool {
        var next = table;
        while (true) {
            const info = try self.db.openTable(next);
            defer info.deinit(self.db.allocator);
            if (!info.isPartition()) return false;
            if (foreign_key.hasTable(names, info.parent)) return true;
            next = try self.arena.dupe(u8, info.parent);
        }
    }

    fn mayCheckpoint(self: *const Check) EngineError!void {
        const db = self.db;
        const needed = predefined_role.checkpoint;
        if (self.asker.is(needed)) return;
        const text = "permission denied to execute CHECKPOINT command";
        const failed = access.refuse(db, "", text, .{});
        const reason = "Only roles with privileges of the \"{s}\" role may execute this command.";
        db.detail.explain(reason, .{needed});
        return failed;
    }

    /// The query of a COPY goes through `access.checkRows`.
    fn mayCopy(self: *const Check, copy: *const ast.CopyStmt) EngineError!void {
        const db = self.db;
        const is_from = copy.direction == .from;
        const needed = if (is_from) predefined_role.read_files else predefined_role.write_files;
        if (copy.path != null and !self.asker.is(needed)) {
            const way = if (is_from) "from" else "to";
            const text = "permission denied to COPY {s} a file";
            const failed = access.refuse(db, "", text, .{way});
            db.detail.explain("Only roles with privileges of the \"{s}\" role may COPY {s} a " ++
                "file.", .{ needed, way });
            db.detail.suggest("Anyone can COPY to stdout or from stdin. psql's \\copy command " ++
                "also works for anyone.", .{});
            return failed;
        }
        if (copy.source != .table) return;
        const name = copy.source.table.name;
        const kind = try relation.kindOf(db, name) orelse return;
        if (kind == .index or kind == .@"composite type") return;
        const given = copy.source.table.columns;
        const columns = if (given.len > 0) given else try grant.columnNames(db, self.arena, name);
        const wanted: Privilege = if (copy.direction == .from) .insert else .select;
        if (try self.asker.hasColumns(db, self.arena, name, columns, wanted)) return;
        return access.denied(db, &.{ .kind = .table, .name = name });
    }

    // ── Types, functions and triggers ──

    fn aboutType(self: *const Check, stmt: *const ast.Stmt) EngineError!void {
        switch (stmt.*) {
            .create_type => |*create| {
                try self.mayCreate(create.name);
                for (create.fields orelse &.{}) |*field| try self.mayUse(&field.type.modifier);
            },
            .create_domain => |*create| {
                try self.mayCreate(create.name);
                try self.mayUse(&create.base.modifier);
            },
            .alter_type => |*alter| {
                try self.ownsType(alter.name);
                if (alter.action == .move_to) try self.mayCreate(alter.action.move_to);
            },
            .alter_domain => |*alter| {
                try self.ownsType(alter.name);
                if (alter.action == .move_to) try self.mayCreate(alter.action.move_to);
            },
            .drop_type, .drop_domain => |*drop| for (drop.names) |name| {
                if (!try self.ownsSchemaOf(name)) try self.ownsType(name);
            },
            else => unreachable, // SAFETY: `check` calls this for these six.
        }
    }

    fn mayWriteIn(self: *const Check, language: []const u8) EngineError!void {
        const is_known = std.mem.eql(u8, language, "plpgsql") or std.mem.eql(u8, language, "sql");
        if (is_known) try self.needs(&.{ .kind = .language, .name = language }, .usage);
    }

    fn aboutFunction(self: *const Check, stmt: *const ast.Stmt) EngineError!void {
        switch (stmt.*) {
            .create_function => |*create| {
                try self.mayCreate(create.name);
                if (create.aggregate == null) try self.mayWriteIn(create.language);
                for (create.parameters) |*parameter| try self.mayUse(&parameter.type.modifier);
                const kind: ast.RoutineKind = if (create.aggregate != null)
                    .aggregate
                else if (create.is_procedure) .procedure else .function;
                if (!create.or_replace) return;
                try self.ownsFunction(kind, create.name, create.parameters);
            },
            .alter_function => |*alter| {
                // As in PostgreSQL, also for a procedure.
                const own = try self.findFunction(alter.kind, alter.name, alter.parameters);
                if (own) |function| {
                    const word = if (function.aggregate != null) "aggregate" else "function";
                    try self.owns(.function, word, function.name);
                }
                if (alter.action == .rename) try self.mayCreate(alter.action.rename);
            },
            .drop_function => |*drop| {
                for (drop.functions) |*own| {
                    if (try self.ownsSchemaOf(own.name)) continue;
                    try self.ownsFunction(drop.kind, own.name, own.parameters);
                }
            },
            else => unreachable, // SAFETY: `check` calls this for these three.
        }
    }

    fn aboutTrigger(self: *const Check, stmt: *const ast.Stmt) EngineError!void {
        const db = self.db;
        switch (stmt.*) {
            .create_trigger => |*create| {
                const table = create.table_name;
                if (try relation.kindOf(db, table) == null) return;
                try self.needs(&.{ .kind = .table, .name = table }, .trigger);
                if (create.action != .function) return;
                const name = create.action.function.name;
                const own = try self.findFunction(.function, name, &.{}) orelse return;
                try self.needs(&.{ .kind = .function, .name = own.name }, .execute);
            },
            .alter_trigger => |*alter| {
                const table = alter.table_name orelse try self.tableOfTrigger(alter.name);
                if (table) |own| try self.ownsRelation(own);
            },
            .drop_trigger => |*drop| {
                const table = drop.table_name orelse try self.tableOfTrigger(drop.name);
                if (table) |own| try self.ownsTableOf(own);
            },
            else => unreachable, // SAFETY: `check` calls this for these three.
        }
    }

    // ── The others ──

    fn aboutSchema(self: *const Check, change: *const ast.SchemaStmt) EngineError!void {
        switch (change.*) {
            .create => |*create| {
                try self.needs(&own_database, .create);
                if (create.owner) |owner| try self.maySetRole(owner);
            },
            .rename => |*names| {
                try self.ownsSchema(names.old_name);
                try self.needs(&own_database, .create);
            },
            .drop => |*drop| for (drop.names) |name| try self.ownsSchema(name),
        }
    }

    /// All extensions belong to the user that every database has. Those that Silica knows are safe
    /// for everybody who may make something in the database.
    fn aboutExtension(self: *const Check, change: *const ast.ExtensionStmt) EngineError!void {
        const db = self.db;
        const names: []const []const u8 = switch (change.*) {
            .create => |*create| {
                if (try self.has(&own_database, .create)) return;
                const own = extension.find(create.name) orelse return;
                const is_there = extension.isThere(&db.catalog, own) catch |err|
                    return Database.catalogError(err);
                if (is_there) return;
                const text = "permission denied to create extension \"{s}\"";
                const failed = access.refuse(db, create.name, text, .{create.name});
                db.detail.suggest("Must have CREATE privilege on current database to create " ++
                    "this extension.", .{});
                return failed;
            },
            .update => |*update| &.{update.name},
            .move => |*move| &.{move.name},
            .drop => |*drop| drop.names,
        };
        for (names) |name| {
            const own = extension.find(name) orelse continue;
            const is_there = extension.isThere(&db.catalog, own) catch |err|
                return Database.catalogError(err);
            if (is_there) return access.notOwner(db, "extension", name);
        }
    }

    fn maySetRole(self: *const Check, name: []const u8) EngineError!void {
        const db = self.db;
        const user = db.catalog.user.current;
        if (!try role.exists(db, name)) return;
        if (try role.isReached(db, self.arena, user, name)) return;
        return access.refuse(db, name, "must be able to SET ROLE \"{s}\"", .{name});
    }

    fn mayGiveAway(self: *const Check, alter: *const ast.AlterOwnerStmt) EngineError!void {
        const db = self.db;
        const name = alter.name;
        const kind: Kind = switch (alter.kind) {
            .table, .view, .materialized_view, .sequence, .index => relation: {
                try self.ownsRelation(name);
                break :relation switch (try relation.kindOf(db, name) orelse return) {
                    .index => return,
                    .sequence => .sequence,
                    .@"composite type" => .type,
                    .table, .view, .@"materialized view" => .table,
                };
            },
            .function, .procedure, .aggregate, .routine => {
                const wanted: ast.RoutineKind = switch (alter.kind) {
                    .function => .function,
                    .procedure => .procedure,
                    .aggregate => .aggregate,
                    else => .routine,
                };
                const own = try self.findFunction(wanted, name, alter.parameters) orelse return;
                try self.owns(.function, @tagName(wanted), own.name);
                return self.mayGiveTo(&.{ .kind = .function, .name = own.name }, alter.owner);
            },
            .type, .domain => named: {
                try self.ownsType(name);
                break :named .type;
            },
            .schema => named: {
                try self.ownsSchema(name);
                break :named .schema;
            },
            .database => {
                try self.owns(.database, "database", name);
                try self.maySetRole(alter.owner);
                if (self.asker.attributes.createdb) return;
                const text = "permission denied to change owner of database";
                return access.refuse(db, name, text, .{});
            },
        };
        try self.mayGiveTo(&.{ .kind = kind, .name = name }, alter.owner);
    }

    /// The new owner needs what it would need to make the object.
    pub fn mayGiveTo(self: *const Check, place: *const Place, owner: []const u8) EngineError!void {
        const db = self.db;
        if (!try role.exists(db, owner)) return;
        if (std.mem.eql(u8, try grant.ownerOf(db, self.arena, place), owner)) return;
        try self.maySetRole(owner);
        if (place.kind == .schema) return self.needs(&own_database, .create);
        if (temporary.isName(place.name)) return;
        const new = try Asker.ofRole(db, owner) orelse return;
        const own: Place = .{ .kind = .schema, .name = schema.split(place.name).schema };
        if (!try new.has(db, self.arena, &own, .create)) return access.denied(db, &own);
    }

    fn mayComment(self: *const Check, comment: *const ast.CommentStmt) EngineError!void {
        const name = comment.name;
        switch (comment.kind) {
            .table, .view, .materialized_view, .index, .sequence => try self.ownsRelation(name),
            .column => try self.ownsTableOf(name),
            .constraint, .trigger, .policy => try self.ownsTableOf(comment.owner),
            .schema => try self.ownsSchema(name),
            .function => try self.ownsFunction(.function, name, comment.parameters),
            .procedure => try self.ownsFunction(.procedure, name, comment.parameters),
            .aggregate => try self.ownsFunction(.aggregate, name, comment.parameters),
            .routine => try self.ownsFunction(.routine, name, comment.parameters),
            .type, .domain => try self.ownsType(name),
            .domain_constraint => try self.ownsType(comment.owner),
            .extension => return access.notOwner(self.db, "extension", name),
            .cast => {}, // `own_cast.commented` asks for the owner of its types.
        }
    }

    /// Of a statement that does not say it.
    fn tableOfTrigger(self: *const Check, name: []const u8) EngineError!?[]const u8 {
        const found = try routine.findTrigger(self.db, self.arena, name, null) orelse return null;
        return found.table;
    }
};

// ── Statements that go through tables ──

/// Whether VACUUM and its like may look at a table. If not, they leave it out.
pub fn mayMaintain(db: *Database, name: []const u8, comptime verb: []const u8) EngineError!bool {
    const asker = try Asker.ofRole(db, db.catalog.user.current) orelse return true;
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const own: Check = .{ .db = db, .arena = arena.allocator(), .asker = &asker };
    if (try own.foreignKind(name) == null) return true;
    const text = "permission denied to " ++ verb ++ " \"{s}\", skipping it";
    try notice.warn(db, "01000", text, .{schema.ownName(name)});
    return false;
}

/// LOCK TABLE. One that keeps nobody out needs only some privilege for the rows.
pub fn checkLock(db: *Database, name: []const u8, mode: ast.LockMode) EngineError!void {
    const asker = try Asker.ofRole(db, db.catalog.user.current) orelse return;
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const place: Place = .{ .kind = .table, .name = name };
    const own: Check = .{ .db = db, .arena = arena.allocator(), .asker = &asker };
    for ([_]Privilege{ .update, .delete, .truncate, .insert, .select }) |each| {
        if (mode == .writers and (each == .insert or each == .select)) break;
        if (try own.has(&place, each)) return;
    }
    return access.denied(db, &place);
}

// ── GRANT and REVOKE ──

/// What of `wanted` the user of the session can give to others or take from them. That is
/// everything if the object belongs to it, and otherwise what it has got WITH GRANT OPTION.
pub fn mayGive(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.GrantStmt,
    place: *const Place,
    list: *const List,
    wanted: Set,
) EngineError!Set {
    const asker = try Asker.ofRole(db, db.catalog.user.current) orelse return wanted;
    if (asker.is(try grant.ownerOf(db, arena, place))) return wanted;
    var held: Held = .{ .asker = &asker };
    held.add(list);
    if (place.kind == .column) {
        const table: Place = .{ .kind = .table, .name = place.owner };
        if (try grant.listOf(db, arena, &table)) |*known| held.add(known);
    }
    if (held.privileges.count() == 0) return access.denied(db, place);
    const allowed = wanted.intersectWith(held.options);
    if (!stmt.is_grant and allowed.count() > 0) {
        const text = "only its owner can revoke a privilege for {s}";
        const failed = db.refuse("0A000", "", text, .{try grant.describe(db, arena, place)});
        db.detail.explain("Silica does not keep who has granted a privilege.", .{});
        return failed;
    }
    const is_all = for (stmt.privileges) |*each| {
        if (each.name.len == 0) break true;
    } else false;
    if (allowed.eql(wanted) or (is_all and allowed.count() > 0)) return allowed;
    const how_many = if (allowed.count() == 0) "no" else "not all";
    const verb = if (stmt.is_grant) "were granted" else "could be revoked";
    const code: *const [5:0]u8 = if (stmt.is_grant) "01007" else "01006";
    if (place.kind == .column) {
        const text = "{s} privileges {s} for column \"{s}\" of relation \"{s}\"";
        try notice.warn(db, code, text, .{
            how_many, verb, place.name, schema.ownName(place.owner),
        });
    } else {
        const args = .{ how_many, verb, schema.ownName(place.name) };
        try notice.warn(db, code, "{s} privileges {s} for \"{s}\"", args);
    }
    return allowed;
}

/// What the roles of somebody have got for an object.
const Held = struct {
    asker: *const Asker,
    privileges: Set = .empty,
    options: Set = .empty,

    fn add(self: *Held, list: *const List) void {
        for (list.items.items) |*item| {
            if (item.grantee.len > 0 and !self.asker.is(item.grantee)) continue;
            self.privileges.setUnion(item.privileges);
            self.options.setUnion(item.options);
        }
    }
};

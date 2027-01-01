//! What a database knows about its own tables, views, types and functions, in the form that
//! PostgreSQL has for it. psql, drivers, ORMs and tools for migrations read it from the tables of
//! the schemas `pg_catalog` and `information_schema`.
//!
//! None of it is stored. `Snapshot` has all objects of the catalog with a number for each, and
//! makes the rows of a system table when a statement reads it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const cast = @import("cast.zig");
const catalog = @import("catalog.zig");
const Catalog = catalog.Catalog;
const IndexInfo = catalog.IndexInfo;
const TableInfo = catalog.TableInfo;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const enumeration = @import("enumeration.zig");
const Domain = @import("domain.zig").Domain;
const extended = @import("extended.zig");
const extension = @import("extension.zig");
const Composite = @import("composite.zig").Composite;
const Enumeration = enumeration.Enumeration;
const grant = @import("grant.zig");
const function_list = @import("function_list.zig");
const overload = @import("overload.zig");
const predefined_role = @import("predefined_role.zig");
const Ready = @import("ready_trigger.zig").Ready;
const own_function = @import("own_function.zig");
const Pages = @import("../storage/pages.zig").Pages;
const privilege = @import("privilege.zig");
const schema_mod = @import("schema.zig");
const sequence = @import("sequence.zig");
const StoredFunction = @import("stored_function.zig").StoredFunction;
const Sequence = sequence.Sequence;
const system_rows = @import("system_rows.zig");
const system_tables = @import("system_tables.zig");
const system_types = @import("system_types.zig");
const system_views = @import("system_views.zig");
const temporary = @import("temporary.zig");
const typing = @import("typing.zig");
const Value = @import("executor.zig").Value;

/// The schema whose tables have their schema in the name, because it is not searched.
pub const standard_schema = "information_schema";

/// Whether a query can read a table of the system with this name.
pub fn has(name: []const u8) bool {
    return system_tables.find(name) != null or system_views.find(name) != null;
}

/// The table for a query that reads it, or null. The columns are not to be freed.
pub fn tableInfo(name: []const u8) ?TableInfo {
    const table = system_tables.find(name) orelse return null;
    return .{ .name = table.name(), .columns = table.columns, .constraints = &.{} };
}

/// The numbers of the schemas that every database has.
pub const Schema = enum(u32) {
    pg_catalog = 11,
    public = 2200,
    information_schema = 13_000,
};

/// The number of the role that every database has.
pub const owner = 10;
/// The one database that a file is.
pub const database_number = 5;
/// Of `pg_default`. The next one is `pg_global`.
pub const first_tablespace = 1663;
/// The name of that role, and of the database.
pub const own_name = privilege.own_name;

pub const Relation = struct {
    number: u32,
    /// As the catalog has it, with its schema.
    name: []const u8,
    /// The name alone.
    own: []const u8,
    /// The number of its schema.
    schema: u32,
    kind: Kind,
    /// The type of its rows, or 0 if it has none.
    row_type: u32 = 0,

    pub const Kind = union(enum) {
        table: *const TableInfo,
        index: Index,
        view: *const View,
        sequence: *const Counter,
        /// A type of rows without a table.
        composite: *const Composite,
        /// One of the tables of the system.
        system: *const system_tables.Table,
        system_view: *const system_views.View,
    };

    pub const Index = struct { table: *const TableInfo, table_number: u32, info: *const IndexInfo };
};

pub const View = struct {
    info: Catalog.ViewInfo,
    columns: []const typing.Column,
};

pub const Counter = struct { name: []const u8, sequence: Sequence };

/// A type that is not one of the system. A table and a view have one for their rows.
pub const OwnType = struct {
    number: u32,
    array: u32,
    /// These three are as those of a relation.
    name: []const u8,
    own: []const u8,
    schema: u32,
    kind: union(enum) {
        enumeration: *const Enumeration,
        domain: *const Domain,
        /// The number of the table or the view.
        row_of: u32,
        /// The number of the relation that has its fields.
        composite: u32,
        of_extension: *const extension.Extension,
    },
};

pub const Function = struct {
    number: u32,
    own: []const u8,
    schema: u32,
    info: *const StoredFunction,
};

/// The objects of a database as one statement sees them. A session keeps it for the next statement,
/// and whoever reads rows of it holds it.
pub const Snapshot = struct {
    db: *Database,
    arena: std.heap.ArenaAllocator,
    /// Reads the same as the one of `db`, but gives what it reads to the arena.
    catalog: Catalog,
    version: Version,
    /// That of `search_path`, because some rows have names that depend on it.
    path_key: u64,
    user_count: u32 = 1,
    /// The numbers of the types of the extensions that the database has.
    extension_types: std.StringArrayHashMapUnmanaged(u32) = .empty,
    /// The names of the schemas.
    schemas: std.AutoArrayHashMapUnmanaged(u32, []const u8) = .empty,
    relations: std.AutoArrayHashMapUnmanaged(u32, Relation) = .empty,
    relation_numbers: std.StringHashMapUnmanaged(u32) = .empty,
    types: std.AutoArrayHashMapUnmanaged(u32, OwnType) = .empty,
    /// The numbers of the types that CREATE TYPE and CREATE DOMAIN have made.
    type_numbers: std.StringHashMapUnmanaged(u32) = .empty,
    functions: std.AutoArrayHashMapUnmanaged(u32, Function) = .empty,
    roles: std.AutoArrayHashMapUnmanaged(u32, Catalog.RoleInfo) = .empty,
    /// The numbers of the objects by their kinds and names.
    numbers: std.StringHashMapUnmanaged(u32) = .empty,
    /// No two objects have the same number.
    taken: std.AutoHashMapUnmanaged(u32, void) = .empty,
    rows: std.EnumArray(system_tables.Id, ?[]const []const Value) = .initFill(null),
    /// The lists of GRANT by the texts of their places, once somebody has asked for one.
    privileges: ?std.StringHashMapUnmanaged(privilege.List) = null,

    /// Says whether the catalog is as it was.
    const Version = union(enum) {
        commit: u64,
        change: struct { transaction: u64, count: u64 },
        /// Nobody can tell.
        unknown,

        fn now(pages: *const Pages) Version {
            return switch (pages.source) {
                .lease => |lease| .{ .commit = lease.snapshot.lsn },
                .past => .unknown,
                .idle, .transaction => if (!pages.is_writing) .unknown else .{ .change = .{
                    .transaction = pages.transaction_count,
                    .count = pages.schema_change_count,
                } },
            };
        }

        fn isSame(a: Version, b: Version) bool {
            return a != .unknown and std.meta.eql(a, b);
        }
    };

    /// The one for the pages that `db` reads now. The caller has to `release` it.
    pub fn open(db: *Database) EngineError!*Snapshot {
        const version: Version = .now(db.pages);
        if (db.system_snapshot) |known| {
            // These change without the catalog.
            const has_more = known.rows.get(.pg_settings) != null or
                known.rows.get(.pg_locks) != null or
                known.rows.get(.pg_cursors) != null or
                known.rows.get(.pg_file_settings) != null or
                known.rows.get(.pg_prepared_statements) != null or
                known.rows.get(.pg_stat_activity) != null or
                known.rows.get(.pg_stat_all_indexes) != null or
                known.rows.get(.pg_stat_all_tables) != null or
                known.rows.get(.pg_stat_archiver) != null or
                known.rows.get(.pg_stat_bgwriter) != null or
                known.rows.get(.pg_stat_database) != null or
                known.rows.get(.pg_stat_replication) != null or
                known.rows.get(.pg_stat_wal_receiver) != null or
                known.rows.get(.pg_stat_xact_all_tables) != null or
                known.rows.get(.pg_stats) != null or // As far as the user may read the tables.
                known.rows.get(.pg_timezone_abbrevs) != null or
                known.rows.get(.pg_timezone_names) != null;
            const has_same_path = known.path_key == db.catalog.path.key;
            if (known.version.isSame(version) and has_same_path and !has_more) {
                return known.share();
            }
            db.system_snapshot = null;
            known.release();
        }
        const self = try db.allocator.create(Snapshot);
        self.* = .{
            .db = db,
            .arena = .init(db.allocator),
            .catalog = undefined,
            .version = version,
            .path_key = db.catalog.path.key,
        };
        errdefer self.release();
        self.catalog = .open(self.arena.allocator(), db.pages);
        self.catalog.columnsOfView = &columnsOfView;
        self.catalog.temporary = db.catalog.temporary;
        try self.read();
        db.system_snapshot = self.share();
        return self;
    }

    /// See `Catalog.ColumnsOfView`.
    fn columnsOfView(
        own: *Catalog,
        arena: Allocator,
        name: []const u8,
    ) anyerror!?[]Composite.Field {
        const self: *Snapshot = @alignCast(@fieldParentPtr("catalog", own));
        return self.db.fieldsOfView(arena, name);
    }

    fn share(self: *Snapshot) *Snapshot {
        self.user_count += 1;
        return self;
    }

    pub fn release(self: *Snapshot) void {
        self.user_count -= 1;
        if (self.user_count > 0) return;
        const gpa = self.arena.child_allocator;
        self.arena.deinit();
        gpa.destroy(self);
    }

    /// The rows of a table of the system.
    pub fn rowsOf(self: *Snapshot, id: system_tables.Id) EngineError![]const []const Value {
        if (self.rows.get(id)) |known| return known;
        const rows = try system_rows.make(self, id);
        self.rows.set(id, rows);
        return rows;
    }

    /// Null for an object of the first user for which there was no GRANT and no REVOKE.
    pub fn privilegesOf(
        self: *Snapshot,
        place: *const privilege.Place,
    ) EngineError!?privilege.List {
        const arena = self.arena.allocator();
        if (self.privileges == null) {
            var lists: std.StringHashMapUnmanaged(privilege.List) = .empty;
            for (try grant.all(self.db, arena)) |*known| {
                try lists.put(arena, try known.place.text(arena), known.list);
            }
            self.privileges = lists;
        }
        const known = self.privileges.?.get(try place.text(arena));
        if (known != null or !privilege.List.isShown(place)) return known;
        return try .initialOf(arena, place, privilege.own_name);
    }

    // ── Numbers ──

    /// The number of an object that a statement has made. It follows from the name, so that it is
    /// the same in the next statement, in another session and after a restart.
    pub fn numberFor(
        self: *Snapshot,
        kind: []const u8,
        first: []const u8,
        second: []const u8,
    ) Allocator.Error!u32 {
        const arena = self.arena.allocator();
        const key = try std.mem.join(arena, "\x00", &.{ kind, first, second });
        const known = try self.numbers.getOrPut(arena, key);
        if (known.found_existing) return known.value_ptr.*;
        // Some programs read the numbers as an INTEGER.
        const count = std.math.maxInt(i32) - number_min;
        var place = std.hash.Fnv1a_32.hash(key) % count;
        while (true) : (place = (place + 1) % count) {
            const entry = try self.taken.getOrPut(arena, number_min + place);
            if (!entry.found_existing) break;
        }
        known.value_ptr.* = number_min + place;
        return known.value_ptr.*;
    }

    /// PostgreSQL has its own objects below.
    const number_min = 16_384;

    // ── Reading the catalog ──

    fn read(self: *Snapshot) EngineError!void {
        self.readSchemas() catch |err| return Database.catalogError(err);
        for (std.enums.values(extended.Kind)) |kind| {
            const numbers = kind.numbers();
            try self.taken.put(self.arena.allocator(), numbers.type, {});
            try self.taken.put(self.arena.allocator(), numbers.array, {});
        }
        for (&system_tables.tables) |*table| {
            try self.addRelation(.{
                .number = table.number,
                .name = table.name(),
                .own = table.name(),
                .schema = @backingInt(Schema.pg_catalog),
                .kind = .{ .system = table },
            });
        }
        for (system_views.views.values()) |*view| {
            const standard = std.mem.cutPrefix(u8, view.name, system_views.information_schema);
            const schema: Schema = if (standard == null) .pg_catalog else .information_schema;
            try self.addRelation(.{
                .number = try self.numberFor("system view", view.name, ""),
                .name = view.name,
                .own = standard orelse view.name,
                .schema = @backingInt(schema),
                .kind = .{ .system_view = view },
            });
        }
        self.readAll() catch |err| return Database.catalogError(err);
    }

    fn readSchemas(self: *Snapshot) !void {
        const arena = self.arena.allocator();
        for (std.enums.values(Schema)) |schema| {
            const name = @tagName(schema);
            if (schema == .public and !try self.catalog.schemaExists(name)) continue;
            try self.schemas.put(arena, @backingInt(schema), name);
        }
        for (try self.catalog.listEntries(arena, .schema)) |entry| {
            if (std.mem.eql(u8, entry.name, schema_mod.public)) continue;
            if (temporary.isSchema(entry.name) and !self.isOwn(entry.name)) continue;
            const number = try self.numberFor("schema", entry.name, "");
            try self.schemas.put(arena, number, entry.name);
        }
    }

    fn readAll(self: *Snapshot) !void {
        const own_catalog = &self.catalog;
        const arena = self.arena.allocator();
        for (try self.entriesOf(.type)) |entry| try self.addType(entry.name);
        for (try self.entriesOf(.domain)) |entry| try self.addType(entry.name);
        for (try self.entriesOf(.composite)) |entry| try self.addComposite(entry.name);
        try self.addTypesOfExtensions();
        for (try self.entriesOf(.table)) |entry| try self.addTable(entry.name);
        for (try self.entriesOf(.sequence)) |entry| {
            const counter = try arena.create(Counter);
            counter.* = .{ .name = entry.name, .sequence = try .read(entry.value) };
            try self.addSequence(counter);
        }
        for (try self.entriesOf(.function)) |entry| {
            const number = try self.numberFor("function", entry.name, "");
            const info = try own_catalog.getFunction(entry.name);
            const place = self.placeOf(entry.name);
            try self.functions.put(arena, number, .{
                .number = number,
                .own = place.own,
                .schema = place.schema,
                .info = info,
            });
        }
        for (&predefined_role.all) |*role| {
            const info: Catalog.RoleInfo = .{ .name = role.name, .allocator = arena };
            try self.roles.put(arena, role.number, info);
        }
        for (try own_catalog.listEntries(arena, .role)) |entry| {
            // An earlier version let users take the names.
            if (predefined_role.find(entry.name) != null) continue;
            if (std.mem.eql(u8, entry.name, own_name)) continue; // It is there only for a password.
            const number = try self.numberFor("role", entry.name, "");
            try self.roles.put(arena, number, try own_catalog.getRole(entry.name));
        }
        for (try self.entriesOf(.view)) |entry| try self.addView(entry.name);
    }

    /// Without what is temporary in other sessions.
    fn entriesOf(self: *Snapshot, kind: Catalog.EntryKind) ![]const Catalog.Entry {
        const arena = self.arena.allocator();
        var own: std.ArrayList(Catalog.Entry) = .empty;
        for (try self.catalog.listEntries(arena, kind)) |entry| {
            const name = schema_mod.split(entry.name).schema;
            if (!temporary.isSchema(name) or self.isOwn(name)) try own.append(arena, entry);
        }
        return own.items;
    }

    /// Whether the temporary schema with this name is the one of the session.
    fn isOwn(self: *const Snapshot, name: []const u8) bool {
        const has_one = self.db.catalog.temporary.mark != null;
        return has_one and std.mem.eql(u8, name, self.db.catalog.temporary.name);
    }

    fn addRelation(self: *Snapshot, relation: Relation) Allocator.Error!void {
        const arena = self.arena.allocator();
        try self.relations.putNoClobber(arena, relation.number, relation);
        // Of a table of the system and one of a user, a query finds the latter.
        try self.relation_numbers.put(arena, relation.name, relation.number);
    }

    fn addNamed(self: *Snapshot, name: []const u8, kind: Relation.Kind) Allocator.Error!u32 {
        const number = try self.numberFor("relation", name, "");
        const place = self.placeOf(name);
        var relation: Relation = .{
            .number = number,
            .name = name,
            .own = place.own,
            .schema = place.schema,
            .kind = kind,
        };
        if (kind == .table or kind == .view) {
            relation.row_type = try self.numberFor("row type", name, "");
            try self.types.put(self.arena.allocator(), relation.row_type, .{
                .number = relation.row_type,
                .array = try self.numberFor("row type", name, "[]"),
                .name = name,
                .own = place.own,
                .schema = place.schema,
                .kind = .{ .row_of = number },
            });
        }
        if (kind == .composite) relation.row_type = try self.numberFor("type", name, "");
        try self.addRelation(relation);
        return number;
    }

    fn addType(self: *Snapshot, name: []const u8) !void {
        const labels = try self.catalog.findEnumeration(name);
        return self.addOwnType(name, if (labels) |found|
            .{ .enumeration = found }
        else
            .{ .domain = (try self.catalog.findDomain(name)).? });
    }

    fn addComposite(self: *Snapshot, name: []const u8) !void {
        const composite = try self.catalog.findComposite(name) orelse return;
        const number = try self.addNamed(composite.name, .{ .composite = composite });
        try self.addOwnType(composite.name, .{ .composite = number });
    }

    fn addOwnType(
        self: *Snapshot,
        name: []const u8,
        kind: @FieldType(OwnType, "kind"),
    ) Allocator.Error!void {
        const arena = self.arena.allocator();
        const number = try self.numberFor("type", name, "");
        const array = try self.numberFor("type", name, "[]");
        const place = self.placeOf(name);
        try self.types.put(arena, number, .{
            .number = number,
            .array = array,
            .name = name,
            .own = place.own,
            .schema = place.schema,
            .kind = kind,
        });
        try self.type_numbers.put(arena, name, number);
    }

    fn addTypesOfExtensions(self: *Snapshot) !void {
        const arena = self.arena.allocator();
        for (&extension.all) |*brought| {
            if (brought.types.len == 0) continue;
            const found = try self.catalog.getEntry(arena, .extension, brought.name);
            const entry = found orelse continue;
            for (brought.types) |*own| {
                const name = try schema_mod.join(arena, extension.schemaIn(entry), own.name);
                const place = self.placeOf(name);
                const kind = extended.Kind.ofName(own.name);
                const number = if (kind) |known|
                    known.numbers().type
                else
                    try self.numberFor("type", name, "");
                try self.extension_types.put(arena, own.name, number);
                try self.types.put(arena, number, .{
                    .number = number,
                    .array = if (kind) |known|
                        known.numbers().array
                    else
                        try self.numberFor("type", name, "[]"),
                    .name = name,
                    .own = place.own,
                    .schema = place.schema,
                    .kind = .{ .of_extension = brought },
                });
            }
        }
    }

    fn addTable(self: *Snapshot, name: []const u8) !void {
        const arena = self.arena.allocator();
        const table = try arena.create(TableInfo);
        table.* = try self.catalog.getTable(name);
        const number = try self.addNamed(name, .{ .table = table });
        for (table.indexLists()) |indexes| for (indexes) |*index| {
            _ = try self.addNamed(index.index_name, .{ .index = .{
                .table = table,
                .table_number = number,
                .info = index,
            } });
        };
        for (table.columns) |*column| {
            if (!column.flags.autoincrement or column.numbering.sequence.len > 0) continue;
            // It has no entry of its own yet.
            const found = try sequence.peek(self.db, arena, table, column);
            const counter = try arena.create(Counter);
            counter.* = .{ .name = found.name, .sequence = found.sequence };
            counter.sequence.owner = .{ .table = table.name, .column = column.name };
            try self.addSequence(counter);
        }
    }

    fn addSequence(self: *Snapshot, counter: *const Counter) !void {
        _ = try self.addNamed(counter.name, .{ .sequence = counter });
    }

    fn addView(self: *Snapshot, name: []const u8) !void {
        const arena = self.arena.allocator();
        const view = try arena.create(View);
        var tree: ast.AstArena = .init(arena); // Goes with the arena.
        view.* = .{
            .info = try self.catalog.getView(name),
            // Nobody can read a view whose table is gone.
            .columns = typing.columnsOfView(&tree, self.db.typeSource(), name) catch |err|
                if (err == error.OutOfMemory) return err else &.{},
        };
        _ = try self.addNamed(name, .{ .view = view });
    }

    // ── Schemas ──

    const Place = struct { schema: u32, own: []const u8 };

    /// Where something with a name in the catalog is.
    fn placeOf(self: *const Snapshot, full: []const u8) Place {
        const name = schema_mod.split(full);
        // In a database of an earlier version, a name in `public` can have a point.
        const schema = self.findSchema(name.schema) orelse
            return .{ .schema = @backingInt(Schema.public), .own = full };
        return .{ .schema = schema, .own = name.own };
    }

    /// The number of a schema.
    pub fn findSchema(self: *const Snapshot, name: []const u8) ?u32 {
        for (self.schemas.keys(), self.schemas.values()) |number, own| {
            if (std.mem.eql(u8, own, name)) return number;
        }
        return null;
    }

    /// The one of the session, if it has one.
    pub fn temporarySchema(self: *const Snapshot) ?u32 {
        const name = self.db.catalog.temporary.name;
        return if (self.isOwn(name)) self.findSchema(name) else null;
    }

    /// Whether a statement finds something by its name alone. `kind` tells what can hide it.
    pub fn isVisible(self: *const Snapshot, kind: Kind, schema: u32, own: []const u8) bool {
        const system = @backingInt(Schema.pg_catalog);
        const path = &self.db.catalog.path;
        const own_temporary = if (kind == .function) null else self.temporarySchema();
        if (own_temporary) |number| if (!path.has(temporary.alias)) {
            if (schema == number) return true;
            if (self.has(kind, number, own)) return false;
        };
        // Without a word on it, the schema of the system comes first.
        if (!path.has(schema_mod.own)) {
            if (schema == system) return true;
            if (self.has(kind, system, own)) return false;
        }
        for (path.names) |name| {
            const is_temporary = std.mem.eql(u8, name, temporary.alias);
            const found = if (is_temporary) own_temporary else self.findSchema(name);
            const number = found orelse continue;
            if (number == schema) return true;
            if (self.has(kind, number, own)) return false;
        }
        return false;
    }

    pub const Kind = enum { relation, type, function };

    fn has(self: *const Snapshot, kind: Kind, schema: u32, own: []const u8) bool {
        const is_of_system = schema == @backingInt(Schema.pg_catalog);
        switch (kind) {
            .relation => for (self.relations.values()) |*found| {
                if (found.schema == schema and std.mem.eql(u8, found.own, own)) return true;
            },
            .type => {
                if (is_of_system) return system_types.findNamed(own) != null;
                for (self.types.values()) |*found| {
                    if (found.schema == schema and std.mem.eql(u8, found.own, own)) return true;
                }
            },
            .function => {
                if (is_of_system) return own_function.isBuiltin(own);
                for (self.functions.values()) |*found| {
                    if (found.schema == schema and std.mem.eql(u8, found.own, own)) return true;
                }
            },
        }
        return false;
    }

    // ── Finding objects ──

    pub fn findRelation(self: *const Snapshot, name: []const u8) ?*const Relation {
        const number = self.relation_numbers.get(name) orelse return null;
        return self.relations.getPtr(number).?;
    }

    /// The number of the function that a trigger calls, which is the one without parameters.
    pub fn triggerFunction(self: *const Snapshot, name: []const u8) u32 {
        return for (self.functions.values()) |*function| {
            if (function.info.parameters.len > 0) continue;
            if (std.mem.eql(u8, overload.nameOf(function.info.name), name)) break function.number;
        } else if (Ready.isOfSystem(name)) function_list.numberOf(name) orelse 0 else 0;
    }

    /// The number of a type by its name in `pg_type`, as in `_text` for an array of texts. Without
    /// a schema, it is one that a statement would find.
    pub fn findType(self: *const Snapshot, schema: ?u32, name: []const u8) ?u32 {
        const element = std.mem.cutPrefix(u8, name, "_");
        if (schema == null or schema == @backingInt(Schema.pg_catalog)) {
            if (system_types.findNamed(name)) |found| return found.number;
            if (element) |own| if (system_types.findNamed(own)) |found| {
                if (found.array != 0) return found.array;
            };
        }
        for (self.types.values()) |*found| {
            const is_meant = if (schema) |wanted|
                found.schema == wanted
            else
                self.isVisible(.type, found.schema, found.own);
            if (!is_meant) continue;
            if (std.mem.eql(u8, found.own, name)) return found.number;
            if (std.mem.eql(u8, found.own, element orelse continue)) return found.array;
        }
        return null;
    }

    /// The number of a type, or 0 for none.
    pub fn typeNumber(self: *const Snapshot, target: cast.Target) u32 {
        if (target.modifier.domain) |domain| return self.type_numbers.get(domain.name) orelse 0;
        const row = target.modifier.composite;
        if (row == null) if (system_types.numberOf(target)) |number| return number;
        const number = if (target.nameInExtension()) |name|
            self.extension_types.get(name) orelse 0
        else if (row != null and row.?.is_of_table)
            if (self.findRelation(row.?.name)) |relation| relation.row_type else 0
        else
            self.type_numbers.get(target.modifier.typeName()) orelse 0;
        if (number == 0) return 0;
        return if (target.column_type == .array) self.types.get(number).?.array else number;
    }
};

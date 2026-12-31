//! Schemas: what the first name in `app.users` means, and CREATE, ALTER and DROP SCHEMA.
//!
//! The catalog knows something in a schema by both names with a point between them, as the table
//! "app.users". What is in `public` has only its own name there, as in the databases of versions
//! that knew no other schema. The name of a schema has no point, so the first point ends it. A
//! name of its own with a point stands behind "public." in the catalog.

const std = @import("std");
const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const Database = @import("engine.zig").Database;
const default_privilege = @import("default_privilege.zig");
const ownership = @import("ownership.zig");
const privilege = @import("privilege.zig");
const plpgsql = @import("plpgsql.zig");
const role = @import("role.zig");
const domain_type = @import("domain_type.zig");
const EngineError = @import("engine.zig").EngineError;
const enum_type = @import("enum_type.zig");
const extension = @import("extension.zig");
const notice = @import("notice.zig");
const overload = @import("overload.zig");
const own_function = @import("own_function.zig");
const Parser = @import("parser.zig").Parser;
const relation = @import("relation.zig");
const routine = @import("routine.zig");
const sequence = @import("sequence.zig");
const sequence_text = @import("sequence_text.zig");
const StoredFunction = @import("stored_function.zig").StoredFunction;
const system_catalog = @import("system_catalog.zig");
const temporary = @import("temporary.zig");
const Token = @import("tokenizer.zig").Token;
const tokenizer = @import("tokenizer.zig");

pub const public = "public";
/// The schema of what comes with the program.
pub const own = "pg_catalog";
pub const standard = "information_schema";

pub const Name = struct {
    schema: []const u8,
    own: []const u8,

    pub fn isIn(self: *const Name, schema: []const u8) bool {
        return std.mem.eql(u8, self.schema, schema);
    }

    /// As a statement can have it, with quotes where they are needed.
    pub fn format(self: Name, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try tokenizer.writeName(writer, self.schema);
        try writer.writeByte('.');
        try tokenizer.writeName(writer, self.own);
    }
};

/// The two parts of a name in the catalog.
pub fn split(full: []const u8) Name {
    const all = overload.nameOf(full);
    const schema, const name = std.mem.cutScalar(u8, all, '.') orelse
        return .{ .schema = public, .own = all };
    return .{ .schema = schema, .own = name };
}

/// The name without its schema, as most messages have it.
pub fn ownName(full: []const u8) []const u8 {
    return split(full).own;
}

/// The name for a message that calls things as a statement does.
pub fn shown(full: []const u8) Shown {
    return .{ .name = split(full) };
}

pub const Shown = struct {
    name: Name,

    pub fn format(self: Shown, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        const has_schema = !self.name.isIn(public) and !temporary.isSchema(self.name.schema);
        if (has_schema) return self.name.format(writer);
        try tokenizer.writeName(writer, self.name.own);
    }
};

/// Where something of the catalog is, for a statement that says it whatever the path is.
pub fn placeOf(catalog: *Catalog, full: []const u8) !Name {
    const name = split(full);
    if (name.isIn(public) or try catalog.schemaExists(name.schema)) return name;
    // One of an earlier version, which had no schemas and took names with a point.
    return .{ .schema = public, .own = full };
}

/// The name in the catalog.
pub fn join(gpa: Allocator, schema: []const u8, name: []const u8) Allocator.Error![]const u8 {
    assert(std.mem.findScalar(u8, schema, '.') == null);
    const is_short = std.mem.eql(u8, schema, public) and
        std.mem.findScalar(u8, name, '.') == null;
    if (is_short) return name;
    return std.mem.concat(gpa, u8, &.{ schema, ".", name });
}

/// Another thing in the schema of `full`.
pub fn beside(gpa: Allocator, full: []const u8, name: []const u8) Allocator.Error![]const u8 {
    return join(gpa, split(full).schema, name);
}

/// Whether `full` is what `beside` gives for `other` and `name`.
pub fn isBeside(full: []const u8, other: []const u8, name: []const u8) bool {
    // Also in a database of an earlier version, where `name` can have a point.
    if (std.mem.eql(u8, full, name)) return split(full).isIn(split(other).schema);
    const rest = std.mem.cutPrefix(u8, full, split(other).schema) orelse return false;
    return rest.len == name.len + 1 and rest[0] == '.' and std.mem.eql(u8, rest[1..], name);
}

test split {
    const testing = std.testing;
    const cases = [_]struct { []const u8, []const u8, []const u8 }{
        .{ "users", "public", "users" },
        .{ "app.users", "app", "users" },
        .{ "app.a.b", "app", "a.b" },
        .{ "public.a.b", "public", "a.b" },
    };
    for (cases) |case| {
        const full, const schema, const name = case;
        const parts = split(full);
        try testing.expectEqualStrings(schema, parts.schema);
        try testing.expectEqualStrings(name, parts.own);
        const again = try join(testing.allocator, schema, name);
        defer if (again.ptr != name.ptr) testing.allocator.free(again);
        try testing.expectEqualStrings(full, again);
        try testing.expect(isBeside(full, again, name));
        try testing.expect(!isBeside(full, "other.t", name));
    }
}

// ── What the parser asks ──

/// What a name in a statement is for. A call can also be one of a function of the system, but what
/// else names a function means one of a user.
pub const Kind = enum {
    relation,
    index,
    type,
    function,
    routine,
    /// A function that a trigger calls.
    trigger,
};

/// The name in the catalog of what a statement names without a schema.
pub fn find(parser: *Parser, kind: Kind, name: []const u8) Parser.Error![]const u8 {
    if (parser.path.isPlain()) return joined(parser, public, name);
    const catalog = parser.catalog orelse {
        parser.names_own_type = true;
        return name;
    };
    const is_of_system = switch (kind) {
        .relation => system_catalog.has(name),
        .function => own_function.isBuiltin(name),
        .index, .type, .routine, .trigger => false,
    };
    if (is_of_system) return name;
    var schemas = parser.path.reader(catalog, kind);
    while (schemas.next()) |schema| {
        const full = try joined(parser, schema, name);
        if (try isUsed(catalog, kind, full)) return full;
    }
    // The name must not find what is in `public` only.
    if (parser.path.has(public)) return name;
    return join(parser.arena.allocator(), nowhere, name);
}

/// The function that `u.full_name` calls if the row `u` has no such column: one that takes nothing
/// but a row. There can be several with the name, for the rows of other tables.
pub fn findOfRow(
    catalog: *Catalog,
    arena: Allocator,
    name: []const u8,
) ![]const *const StoredFunction {
    if (own_function.isBuiltin(name)) return &.{};
    var found: std.ArrayList(*const StoredFunction) = .empty;
    var schemas = catalog.path.reader(catalog, .function);
    while (schemas.next()) |schema| {
        const full = try join(arena, schema, name);
        const functions = try overload.all(catalog, arena, full);
        for (functions) |function| {
            if (function.is_procedure or function.result.is_set) continue;
            if (!function.takesCount(1)) continue;
            const wanted = &function.parameters[0].type;
            const takes_row = wanted.column_type == .record and wanted.modifier.composite != null;
            if (takes_row) try found.append(arena, function);
        }
        if (functions.len > 0) break;
    }
    return found.items;
}

/// The schema in the names of what a statement has asked for in vain without a schema. There can be
/// none with this name.
const nowhere = "";

/// A name that is not in the catalog, as the statement has it.
pub fn asked(full: []const u8) []const u8 {
    return if (split(full).isIn(nowhere)) ownName(full) else full;
}

/// The table, view or sequence that a text in a statement names without a schema. Null if there is
/// none.
pub fn findPlace(parser: *Parser, name: []const u8) Parser.Error!?[]const u8 {
    if (parser.path.isPlain()) return try joined(parser, public, name);
    const catalog = parser.catalog orelse {
        parser.names_own_type = true;
        return null;
    };
    var schemas = parser.path.reader(catalog, .relation);
    while (schemas.next()) |schema| {
        const full = try joined(parser, schema, name);
        if (try isUsed(catalog, .relation, full)) return full;
    }
    return null;
}

/// As `join`, for a name in a statement.
pub fn joined(parser: *Parser, schema: []const u8, name: []const u8) Parser.Error![]const u8 {
    const full = try join(parser.arena.allocator(), schema, name);
    if (full.ptr == name.ptr or !std.mem.eql(u8, schema, public)) return full;
    const catalog = parser.catalog orelse {
        parser.names_own_type = true;
        return full;
    };
    // A database of an earlier version has a name with a point as it is.
    const has_old = catalog.hasName(name) catch |err| return parserError(err);
    return if (has_old) name else full;
}

/// The schema for something new that the statement gives none. Null if there is none.
pub fn first(parser: *Parser) Parser.Error!?[]const u8 {
    for (parser.path.names) |schema| {
        if (std.mem.eql(u8, schema, temporary.alias)) return try temporary.schemaFor(parser);
        if (canBeName(schema) and try isThere(parser, schema)) return schema;
    }
    return null;
}

pub fn isThere(parser: *Parser, schema: []const u8) Parser.Error!bool {
    const catalog = parser.catalog orelse {
        parser.names_own_type = true;
        return true;
    };
    return catalog.schemaExists(schema) catch |err| parserError(err);
}

/// Whether the names of a user can be in a schema with this name.
fn canBeName(schema: []const u8) bool {
    return std.mem.findScalar(u8, schema, '.') == null and
        !std.mem.eql(u8, schema, own) and !std.mem.eql(u8, schema, standard);
}

fn isUsed(catalog: *Catalog, kind: Kind, full: []const u8) Parser.Error!bool {
    return switch (kind) {
        .relation => hasOne(catalog, full, &.{ .table, .view, .sequence }),
        .index => hasIndex(catalog, full),
        .type => hasOne(catalog, full, &.{ .type, .domain, .table, .view }),
        .function => if (extension.hasFunction(catalog, full)) |is_there|
            if (is_there) true else catalog.functionExists(full)
        else |err|
            err,
        .routine => catalog.functionExists(full),
        .trigger => if (extension.hasTrigger(catalog, full)) |is_there|
            if (is_there) true else catalog.functionExists(full)
        else |err|
            err,
    } catch |err| parserError(err);
}

fn hasOne(catalog: *Catalog, name: []const u8, kinds: []const Catalog.EntryKind) !bool {
    for (kinds) |kind| {
        const entry = try catalog.getEntry(catalog.allocator, kind, name) orelse continue;
        catalog.allocator.free(entry);
        return true;
    }
    return false;
}

fn hasIndex(catalog: *Catalog, name: []const u8) !bool {
    var arena: std.heap.ArenaAllocator = .init(catalog.allocator);
    defer arena.deinit();
    for (try catalog.listTables(arena.allocator())) |table_name| {
        const table = catalog.getTable(table_name) catch |err|
            if (err == error.InvalidSchemaData) continue else return err;
        defer table.deinit(catalog.allocator);
        if (table.hasIndex(name)) return true;
    }
    return false;
}

/// The statement itself finds out what else is wrong with the catalog.
fn parserError(err: anyerror) error{ OutOfMemory, ParseFailed } {
    return if (err == error.OutOfMemory) error.OutOfMemory else error.ParseFailed;
}

/// The schemas in which a statement looks for a name that has none, from `search_path`.
pub const Path = struct {
    /// Some of them may not be there.
    names: []const []const u8 = &.{public},
    /// Another one for each text.
    key: u64 = 0,
    /// Whether it is the one of a session and not of a text that the catalog keeps.
    is_of_session: bool = false,
    /// Whether the session has something temporary, which comes first.
    has_temporary: bool = false,

    /// Whether a name without a schema can only be in `public`.
    pub fn isPlain(self: *const Path) bool {
        if (self.has_temporary) return false;
        var has_public = false;
        for (self.names) |name| {
            if (std.mem.eql(u8, name, own)) continue;
            if (!std.mem.eql(u8, name, public)) return false;
            has_public = true;
        }
        return has_public;
    }

    pub fn has(self: *const Path, schema: []const u8) bool {
        for (self.names) |name| if (std.mem.eql(u8, name, schema)) return true;
        return false;
    }

    /// The schemas that can have something of a user, in the order in which a name is looked for.
    fn reader(self: *const Path, catalog: *Catalog, kind: Kind) Reader {
        const own_temporary = switch (kind) {
            // Nobody should get another function than they mean because of these.
            .function, .routine, .trigger => null,
            .relation, .index, .type => temporary.schemaOf(catalog, self),
        };
        return .{
            .names = self.names,
            .temporary = own_temporary,
            .is_temporary_next = own_temporary != null and !self.has(temporary.alias),
        };
    }

    const Reader = struct {
        names: []const []const u8,
        temporary: ?[]const u8,
        is_temporary_next: bool,

        fn next(self: *Reader) ?[]const u8 {
            if (self.is_temporary_next) {
                self.is_temporary_next = false;
                return self.temporary;
            }
            while (self.names.len > 0) {
                const name = self.names[0];
                self.names = self.names[1..];
                if (std.mem.eql(u8, name, temporary.alias)) return self.temporary orelse continue;
                if (canBeName(name)) return name;
            }
            return null;
        }
    };

    /// Reads the value of the setting. Null if it is no list of names.
    pub fn parse(arena: Allocator, text: []const u8, user: []const u8) Allocator.Error!?Path {
        var names: std.ArrayList([]const u8) = .empty;
        const key = std.hash.Wyhash.hash(0, text);
        const blanks = " \t\r\n";
        var rest = std.mem.trim(u8, text, blanks);
        if (rest.len == 0) return .{ .names = &.{}, .key = key };
        while (true) {
            var name: []const u8 = undefined;
            if (std.mem.startsWith(u8, rest, "\"")) {
                var i: usize = 1;
                var quoted: std.ArrayList(u8) = .empty;
                while (i < rest.len) : (i += 1) {
                    if (rest[i] == '"') {
                        if (i + 1 == rest.len or rest[i + 1] != '"') break;
                        i += 1;
                    }
                    try quoted.append(arena, rest[i]);
                } else return null;
                name = quoted.items;
                rest = std.mem.trimStart(u8, rest[i + 1 ..], blanks);
            } else {
                const end = std.mem.findScalar(u8, rest, ',') orelse rest.len;
                const word = std.mem.trimEnd(u8, rest[0..end], blanks);
                if (std.mem.findAny(u8, word, blanks) != null) return null;
                name = try std.ascii.allocLowerString(arena, word);
                rest = rest[end..];
                if (name.len == 0) return null;
            }
            try names.append(arena, if (std.mem.eql(u8, name, "$user")) user else name);
            if (rest.len == 0) return .{ .names = names.items, .key = key };
            if (rest[0] != ',') return null;
            rest = std.mem.trimStart(u8, rest[1..], blanks);
        }
    }
};

test "a search path" {
    const testing = std.testing;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const cases = [_]struct { []const u8, ?[]const []const u8 }{
        .{ "public", &.{"public"} },
        .{ "\"$user\", public", &.{ "kim", "public" } },
        .{ " App ,\"App\"\t, \"a \"\"b\"\"\" ", &.{ "app", "App", "a \"b\"" } },
        .{ "", &.{} },
        .{ "\"\"", &.{""} },
        .{ "a b", null },
        .{ "a,", null },
        .{ "\"a", null },
        .{ "\"a\"b", null },
    };
    for (cases) |case| {
        const text, const expected = case;
        const path = try Path.parse(arena.allocator(), text, "kim");
        const names = expected orelse {
            try testing.expectEqual(null, path);
            continue;
        };
        try testing.expectEqual(names.len, path.?.names.len);
        for (names, path.?.names) |name, found| try testing.expectEqualStrings(name, found);
    }
}

/// The name in the catalog of a table, a view, an index or a sequence that a text names while a
/// statement runs, as in `nextval('app.numbers')`. Null if there is none.
pub fn findRelation(
    db: *Database,
    arena: Allocator,
    name: *const sequence_text.Name,
) EngineError!?[]const u8 {
    const given: Path = .{
        .names = &.{name.schema orelse ""},
        .has_temporary = db.catalog.path.has_temporary,
    };
    const path = if (name.schema == null) &db.catalog.path else &given;
    var schemas = path.reader(&db.catalog, .relation);
    while (schemas.next()) |schema| {
        const full = try join(arena, schema, name.own);
        if (try relation.kindOf(db, full) != null) return full;
    }
    return null;
}

/// As `first`, for something that a statement makes while it runs.
pub fn firstOf(db: *Database) EngineError!?[]const u8 {
    for (db.catalog.path.names) |name| {
        if (canBeName(name) and try exists(db, name)) return name;
    }
    return null;
}

/// The schemas of the path that are there, without one that no setting names. `arena` owns the
/// list.
pub fn reached(
    db: *Database,
    arena: Allocator,
) error{ OutOfMemory, StorageError }![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    for (db.catalog.path.names) |name| {
        if (std.mem.eql(u8, name, temporary.alias)) {
            const own_name = temporary.schemaOf(&db.catalog, &db.catalog.path) orelse continue;
            try names.append(arena, own_name);
            continue;
        }
        const is_there = exists(db, name) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else error.StorageError;
        if (is_there) try names.append(arena, name);
    }
    return names.items;
}

// ── Statements ───────────────────────

/// Behind `CREATE SCHEMA`.
pub fn parseCreate(parser: *Parser) Parser.Error!ast.SchemaStmt {
    const if_not_exists = try parser.matchIfNotExists();
    const has_name = !parser.checkWord("authorization");
    const name: ?[]const u8 = if (has_name) try parser.expectIdentifier() else null;
    const has_owner = parser.matchWord("authorization");
    const owner: ?[]const u8 = if (has_owner) try role.parseName(parser) else null;
    return .{ .create = .{
        .name = name orelse owner.?,
        .if_not_exists = if_not_exists,
        .owner = owner,
    } };
}

pub fn execute(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.SchemaStmt,
) EngineError![]const u8 {
    try db.checkWriteAllowed();
    switch (stmt.*) {
        .create => |own_stmt| {
            if (own_stmt.owner) |owner| try role.checkThere(db, owner);
            const is_new = try create(
                db,
                arena.allocator(),
                own_stmt.name,
                own_stmt.if_not_exists,
            );
            if (is_new) if (own_stmt.owner) |owner| {
                const place: privilege.Place = .{ .kind = .schema, .name = own_stmt.name };
                try ownership.change(db, arena.allocator(), &place, owner);
            };
            return "CREATE SCHEMA";
        },
        .rename => |*names| {
            try rename(db, arena.allocator(), names);
            return "ALTER SCHEMA";
        },
        .drop => |*own_stmt| {
            try drop(db, arena, own_stmt);
            return "DROP SCHEMA";
        },
    }
}

pub fn exists(db: *Database, name: []const u8) EngineError!bool {
    if (std.mem.eql(u8, name, own) or std.mem.eql(u8, name, standard)) return true;
    return db.catalog.schemaExists(name) catch |err| Database.catalogError(err);
}

/// For something that gets another schema.
pub fn isTaken(db: *Database, full: []const u8) EngineError {
    const name = split(full);
    const why = "relation \"{s}\" already exists in schema \"{s}\"";
    return db.refuse("42P07", name.own, why, .{ name.own, name.schema });
}

pub fn checkThere(db: *Database, name: []const u8) EngineError!void {
    if (try exists(db, name)) return;
    return db.refuse("3F000", name, "schema \"{s}\" does not exist", .{name});
}

/// Tells that DROP ... IF EXISTS has nothing to drop.
pub fn tellMissing(db: *Database, kind: []const u8, full: []const u8) EngineError!void {
    const name = split(asked(full));
    // The one of the session gets made when something comes into it.
    const is_own = name.isIn(temporary.alias) or name.isIn(db.catalog.temporary.name);
    if (!is_own and !try exists(db, name.schema)) {
        return notice.skip(db, "00000", "schema \"{s}\" does not exist", .{name.schema});
    }
    return notice.skip(db, "00000", "{s} \"{s}\" does not exist", .{ kind, name.own });
}

/// Whether there is a new one.
fn create(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    if_not_exists: bool,
) EngineError!bool {
    try checkNewName(db, arena, name);
    if (try exists(db, name)) {
        const why = "schema \"{s}\" already exists";
        if (!if_not_exists) return db.refuse("42P06", name, why, .{name});
        try notice.skip(db, "42P06", why, .{name});
        return false;
    }
    db.catalog.createSchema(name) catch |err| return Database.catalogError(err);
    try default_privilege.apply(db, &.{ .kind = .schema, .name = name });
    return true;
}

fn checkNewName(db: *Database, arena: Allocator, name: []const u8) EngineError!void {
    if (std.mem.startsWith(u8, name, "pg_") and !std.mem.eql(u8, name, own)) {
        const err = db.refuse("42939", name, "unacceptable schema name \"{s}\"", .{name});
        db.detail.explain("The prefix \"pg_\" is reserved for system schemas.", .{});
        return err;
    }
    if (std.mem.findScalar(u8, name, '.') != null) {
        const why = "the name of a schema cannot have a point";
        return db.refuse("0A000", name, why, .{});
    }
    if (std.mem.eql(u8, name, public)) return;
    // Those of an earlier version have a point in their own name.
    const members: Members = try .of(db, arena, name);
    if (members.isEmpty() or try exists(db, name)) return;
    const why = "\"public\" has something with a name that begins with \"{s}.\"";
    return db.refuse("0A000", name, why, .{name});
}

/// The new names would have to come into all that names something in the schema.
fn rename(db: *Database, arena: Allocator, names: *const ast.NewName) EngineError!void {
    const old_name, const new_name = .{ names.old_name, names.new_name };
    try checkThere(db, old_name);
    if (std.mem.eql(u8, old_name, own) or std.mem.eql(u8, old_name, standard)) {
        return isOfSystem(db, old_name);
    }
    try checkNewName(db, arena, new_name);
    if (try exists(db, new_name)) {
        return db.refuse("42P06", new_name, "schema \"{s}\" already exists", .{new_name});
    }
    const members: Members = try .of(db, arena, old_name);
    if (!members.isEmpty()) {
        const why = "only an empty schema can get another name, and \"{s}\" has {d} objects";
        return db.refuse("0A000", old_name, why, .{ old_name, members.count() });
    }
    db.catalog.dropSchema(old_name) catch |err| return Database.catalogError(err);
    db.catalog.createSchema(new_name) catch |err| return Database.catalogError(err);
    db.catalog.moveDescription(
        &.{ .kind = .schema, .name = old_name },
        &.{ .kind = .schema, .name = new_name },
    ) catch |err| return Database.catalogError(err);
    try default_privilege.moveSchema(db, arena, old_name, new_name);
}

fn isOfSystem(db: *Database, name: []const u8) EngineError {
    const text = "permission denied: \"{s}\" is a schema of the system";
    return db.refuse("42501", name, text, .{name});
}

/// What is in a schema.
const Members = struct {
    tables: []const []const u8,
    views: []const []const u8,
    materialized_views: []const []const u8,
    sequences: []const []const u8,
    functions: []const []const u8,
    types: []const []const u8,
    domains: []const []const u8,
    /// Those whose functions are in the schema.
    extensions: []const []const u8,

    fn of(db: *Database, arena: Allocator, schema: []const u8) EngineError!Members {
        return .{
            .tables = try tablesIn(db, arena, schema),
            .views = try viewsIn(db, arena, schema),
            .materialized_views = try named(db, arena, schema, .materialized_view),
            .sequences = try named(db, arena, schema, .sequence),
            .functions = try named(db, arena, schema, .function),
            .types = try named(db, arena, schema, .type),
            .domains = try named(db, arena, schema, .domain),
            .extensions = try extensionsIn(db, arena, schema),
        };
    }

    fn tablesIn(
        db: *Database,
        arena: Allocator,
        schema: []const u8,
    ) EngineError![]const []const u8 {
        var names: std.ArrayList([]const u8) = .empty;
        for (try named(db, arena, schema, .table)) |name| {
            const is_view = db.catalog.hasEntry(.materialized_view, name) catch |err|
                return Database.catalogError(err);
            if (!is_view) try names.append(arena, name);
        }
        return names.items;
    }

    /// Without those that go with an extension.
    fn viewsIn(
        db: *Database,
        arena: Allocator,
        schema: []const u8,
    ) EngineError![]const []const u8 {
        var names: std.ArrayList([]const u8) = .empty;
        for (try named(db, arena, schema, .view)) |name| {
            const of_extension = extension.ofView(&db.catalog, name) catch |err|
                return Database.catalogError(err);
            if (of_extension == null) try names.append(arena, name);
        }
        return names.items;
    }

    fn extensionsIn(
        db: *Database,
        arena: Allocator,
        schema: []const u8,
    ) EngineError![]const []const u8 {
        const entries = db.catalog.listEntries(arena, .extension) catch |err|
            return Database.catalogError(err);
        var names: std.ArrayList([]const u8) = .empty;
        for (entries) |entry| {
            const is_in = std.mem.eql(u8, extension.schemaIn(entry.value), schema);
            if (is_in) try names.append(arena, entry.name);
        }
        return names.items;
    }

    fn named(
        db: *Database,
        arena: Allocator,
        schema: []const u8,
        kind: Catalog.EntryKind,
    ) EngineError![]const []const u8 {
        const entries = db.catalog.listEntries(arena, kind) catch |err|
            return Database.catalogError(err);
        var names: std.ArrayList([]const u8) = .empty;
        for (entries) |entry| {
            if (split(entry.name).isIn(schema)) try names.append(arena, entry.name);
        }
        return names.items;
    }

    fn count(self: *const Members) usize {
        return self.tables.len + self.views.len + self.materialized_views.len +
            self.sequences.len + self.functions.len + self.types.len + self.domains.len +
            self.extensions.len;
    }

    fn isEmpty(self: *const Members) bool {
        return self.count() == 0;
    }
};

pub fn drop(db: *Database, arena: *ast.AstArena, stmt: *const ast.DropStmt) EngineError!void {
    const gpa = arena.allocator();
    for (stmt.names, 0..) |name, i| {
        const is_again = for (stmt.names[0..i]) |before| {
            if (std.mem.eql(u8, before, name)) break true;
        } else false;
        if (is_again) continue;
        if (!try exists(db, name)) {
            const why = "schema \"{s}\" does not exist";
            if (!stmt.if_exists) return db.refuse("3F000", name, why, .{name});
            try notice.skip(db, "00000", why, .{name});
            continue;
        }
        if (std.mem.eql(u8, name, own) or std.mem.eql(u8, name, standard)) {
            return isOfSystem(db, name);
        }
        const members: Members = try .of(db, gpa, name);
        if (!members.isEmpty() and !stmt.cascade) return refuseToDrop(db, gpa, name, &members);
        try dropMembers(db, arena, name);
        db.catalog.forget(&.{ .kind = .schema, .name = name }) catch |err|
            return Database.catalogError(err);
        db.catalog.dropSchema(name) catch |err| return Database.catalogError(err);
        try default_privilege.moveSchema(db, gpa, name, null);
    }
}

fn refuseToDrop(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    members: *const Members,
) EngineError {
    var reasons: std.ArrayList([]const u8) = .empty;
    const kinds = [_]struct { []const u8, []const []const u8 }{
        .{ "extension", members.extensions },
        .{ "type", members.types },
        .{ "type", members.domains },
        .{ "table", members.tables },
        .{ "view", members.views },
        .{ "materialized view", members.materialized_views },
        .{ "sequence", members.sequences },
    };
    for (kinds) |all| {
        const kind, const names = all;
        for (names) |member| {
            const text = "{s} {f} depends on schema {s}";
            const args = .{ kind, shown(member), name };
            try reasons.append(arena, try std.fmt.allocPrint(arena, text, args));
        }
    }
    for (members.functions) |member| {
        const text = "function {s} depends on schema {s}";
        const args = .{ try signOf(db, arena, member), name };
        try reasons.append(arena, try std.fmt.allocPrint(arena, text, args));
    }
    const why = "cannot drop schema {s} because other objects depend on it";
    const err = db.refuse("2BP01", name, why, .{name});
    try relation.explain(db, arena, reasons.items);
    return err;
}

/// `app.f(integer)`
fn signOf(db: *Database, arena: Allocator, function: []const u8) EngineError![]const u8 {
    const found = db.catalog.getFunction(function) catch |err| return Database.catalogError(err);
    return plpgsql.signOf(arena, function, found.arguments());
}

/// Each of these can take others with it, so they are looked up again.
pub fn dropMembers(db: *Database, arena: *ast.AstArena, name: []const u8) EngineError!void {
    const gpa = arena.allocator();
    const extensions = (try Members.of(db, gpa, name)).extensions;
    for (extensions) |own_name| {
        const what = try std.mem.concat(gpa, u8, &.{ "extension ", own_name });
        try notice.tellCascade(db, what);
    }
    const dropped: ast.DropStmt = .{ .names = extensions, .if_exists = false, .cascade = true };
    if (extensions.len > 0) try extension.drop(db, arena, &dropped);
    const views = (try Members.of(db, gpa, name)).views;
    try tellCascades(db, gpa, "view", views);
    if (views.len > 0) {
        try relation.drop(db, arena, .view, &.{ .names = views, .cascade = true });
    }
    const materialized_views = (try Members.of(db, gpa, name)).materialized_views;
    try tellCascades(db, gpa, "materialized view", materialized_views);
    if (materialized_views.len > 0) {
        const all: ast.DropStmt = .{ .names = materialized_views, .cascade = true };
        try relation.drop(db, arena, .@"materialized view", &all);
    }
    const tables = (try Members.of(db, gpa, name)).tables;
    try tellCascades(db, gpa, "table", tables);
    if (tables.len > 0) {
        try relation.drop(db, arena, .table, &.{ .names = tables, .cascade = true });
    }
    const sequences = (try Members.of(db, gpa, name)).sequences;
    try tellCascades(db, gpa, "sequence", sequences);
    try sequence.drop(db, gpa, &.{ .names = sequences, .cascade = true });
    for ((try Members.of(db, gpa, name)).functions) |function| {
        const is_there = db.catalog.hasEntry(.function, function) catch |err|
            return Database.catalogError(err);
        if (!is_there) continue;
        // As in PostgreSQL, also for a procedure.
        const what = try std.mem.concat(gpa, u8, &.{
            "function ", try signOf(db, gpa, function),
        });
        try notice.tellCascade(db, what);
        const stmt: ast.DropFunctionStmt = .{
            .kind = .routine,
            .functions = &.{.{ .name = function, .is_exact = true }},
            .is_cascade = true,
        };
        try routine.dropFunction(db, arena, &stmt);
    }
    const domains = (try Members.of(db, gpa, name)).domains;
    try tellCascades(db, gpa, "type", domains);
    const dropped_domains: ast.DropStmt = .{
        .names = domains,
        .if_exists = false,
        .cascade = true,
    };
    if (domains.len > 0) try domain_type.drop(db, arena, &dropped_domains);
    const types = (try Members.of(db, gpa, name)).types;
    try tellCascades(db, gpa, "type", types);
    const dropped_types: ast.DropStmt = .{ .names = types, .if_exists = false, .cascade = true };
    if (types.len > 0) try enum_type.drop(db, arena, &dropped_types, .type);
}

fn tellCascades(
    db: *Database,
    gpa: Allocator,
    kind: []const u8,
    names: []const []const u8,
) EngineError!void {
    for (names) |name| {
        const what = try std.fmt.allocPrint(gpa, "{s} {f}", .{ kind, shown(name) });
        try notice.tellCascade(db, what);
    }
}

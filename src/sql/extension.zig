//! CREATE EXTENSION and what comes with it.
//!
//! The functions of an extension are a part of the program. They have their names only while a
//! database has the extension, as in PostgreSQL: until then, a user can have functions with the
//! same ones.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Md5 = std.crypto.hash.Md5;
const Sha1 = std.crypto.hash.Sha1;

const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const crypto = @import("crypto_function.zig");
const Database = @import("engine.zig").Database;
const Dependents = @import("dependents.zig").Dependents;
const dump = @import("dump.zig");
const enum_type = @import("enum_type.zig");
const EngineError = @import("engine.zig").EngineError;
const extended = @import("extended.zig");
const hstore = @import("hstore_function.zig");
const notice = @import("notice.zig");
const Parser = @import("parser.zig").Parser;
const privilege = @import("privilege.zig");
const relation = @import("relation.zig");
const schema = @import("schema.zig");
const system_function = @import("system_function.zig");
const system_operators = @import("system_operators.zig");
const changing = system_function.changing;
const fixed = system_function.fixed;
const Function = system_function.Function;
const stable = system_function.stable;
const statistics = @import("statistics_function.zig");
const Target = @import("cast.zig").Target;
const tokenizer = @import("tokenizer.zig");
const trigram = @import("trigram_function.zig");
const unaccent = @import("unaccent.zig");
const uuid = @import("uuid_function.zig");
const vector = @import("vector_function.zig");

pub const Extension = struct {
    name: []const u8,
    version: []const u8,
    description: []const u8,
    /// Whether each database has it from the start.
    is_given: bool = false,
    functions: []const Entry = &.{},
    /// The names of those that only a trigger can call. They are in `ready_trigger.zig`.
    triggers: []const []const u8 = &.{},
    row_functions: []const RowFunction = &.{},
    views: []const View = &.{},
    types: []const Type = &.{},
};

/// One that an extension brings.
pub const Type = struct {
    name: []const u8,
    type: ast.TypeName,

    fn of(comptime kind: extended.Kind) Type {
        return .{ .name = kind.name(), .type = kind.target(0).toAst().? };
    }
};

/// CREATE EXTENSION makes it. All may read it.
const View = struct { name: []const u8, query: []const u8 };

pub const Entry = struct { []const u8, Function };

/// One that gives rows, or one of a type of rows, which the parser has to know.
pub const RowFunction = struct {
    name: []const u8,
    /// Its name behind the parser, which nobody can write.
    own: []const u8,
    /// How DROP EXTENSION calls it.
    sign: []const u8,
};

/// In the order of their names.
pub const all = [_]Extension{
    .{
        // An index of numbers needs nothing more than one of texts, so there is nothing to add but
        // the names of the operator classes.
        .name = system_operators.btree_gin,
        .version = "1.3",
        .description = "support for indexing common datatypes in GIN",
    },
    .{
        // As with `btree_gin`.
        .name = system_operators.btree_gist,
        .version = "1.7",
        .description = "support for indexing common datatypes in GiST",
    },
    .{
        .name = "citext",
        .version = "1.6",
        .description = "data type for case-insensitive character strings",
        .types = &.{.{ .name = "citext", .type = .{ .data_type = .type_citext } }},
    },
    .{
        .name = hstore.name,
        .version = "1.8",
        .description = "data type for storing sets of (key, value) pairs",
        .functions = &hstore.functions,
        .row_functions = &hstore.row_functions,
        .types = &.{.of(.hstore)},
    },
    .{
        .name = "moddatetime",
        .version = "1.0",
        .description = "functions for tracking last modification time",
        .triggers = &.{"moddatetime"},
    },
    .{
        .name = "pgcrypto",
        .version = "1.3",
        .description = "cryptographic functions",
        .functions = &.{
            .{ "crypt", fixed(crypto.crypt, &.{ text, text }, text) },
            .{ "decrypt", fixed(crypto.decrypt, &.{ bytes, bytes, text }, bytes) },
            .{ "decrypt_iv", fixed(
                crypto.decryptWithStart,
                &.{ bytes, bytes, bytes, text },
                bytes,
            ) },
            .{ "digest", fixed(crypto.digest, &.{ text_or_bytes, text }, bytes) },
            .{ "encrypt", fixed(crypto.encrypt, &.{ bytes, bytes, text }, bytes) },
            .{ "encrypt_iv", fixed(
                crypto.encryptWithStart,
                &.{ bytes, bytes, bytes, text },
                bytes,
            ) },
            .{ "gen_random_bytes", changing(crypto.randomBytes, &.{integer}, 1, bytes) },
            .{ "gen_salt", changing(crypto.genSalt, &.{ text, integer }, 1, text) },
            .{ "hmac", fixed(crypto.hmac, &.{ text_or_bytes, text_or_bytes, text }, bytes) },
        },
    },
    .{
        .name = statistics.name,
        .version = "1.10",
        .description = "track planning and execution statistics of all SQL statements executed",
        .functions = &.{.{
            statistics.name ++ "_reset",
            changing(statistics.reset, &statistics.reset_arguments, 0, text),
        }},
        .views = &.{
            .{
                .name = statistics.name,
                .query = "SELECT * FROM " ++ statistics.name ++ "(true)",
            },
            .{
                .name = statistics.name ++ "_info",
                .query = "SELECT * FROM " ++ statistics.name ++ "_info()",
            },
        },
    },
    .{
        .name = "pg_trgm",
        .version = "1.6",
        .description = "text similarity measurement and index searching based on trigrams",
        .functions = &.{
            .{ "set_limit", changing(trigram.setLimit, &.{real}, 1, real) },
            .{ "show_limit", changing(trigram.showLimit, &.{}, 0, real) },
            .{ "show_trgm", fixed(trigram.show, &.{text}, text_list) },
            .{ "similarity", fixed(trigram.similarity(.similarity), &.{ text, text }, real) },
            .{ "similarity_dist", fixed(
                trigram.distance(.similarity, .left),
                &.{ text, text },
                real,
            ) },
            .{ "similarity_op", comparing(.similarity, .left) },
            .{ "strict_word_similarity", fixed(
                trigram.similarity(.strict_word_similarity),
                &.{ text, text },
                real,
            ) },
            .{ "strict_word_similarity_commutator_op", comparing(
                .strict_word_similarity,
                .right,
            ) },
            .{ "strict_word_similarity_dist_commutator_op", fixed(
                trigram.distance(.strict_word_similarity, .right),
                &.{ text, text },
                real,
            ) },
            .{ "strict_word_similarity_dist_op", fixed(
                trigram.distance(.strict_word_similarity, .left),
                &.{ text, text },
                real,
            ) },
            .{ "strict_word_similarity_op", comparing(.strict_word_similarity, .left) },
            .{ "word_similarity", fixed(
                trigram.similarity(.word_similarity),
                &.{ text, text },
                real,
            ) },
            .{ "word_similarity_commutator_op", comparing(.word_similarity, .right) },
            .{ "word_similarity_dist_commutator_op", fixed(
                trigram.distance(.word_similarity, .right),
                &.{ text, text },
                real,
            ) },
            .{ "word_similarity_dist_op", fixed(
                trigram.distance(.word_similarity, .left),
                &.{ text, text },
                real,
            ) },
            .{ "word_similarity_op", comparing(.word_similarity, .left) },
        },
    },
    .{
        .name = "plpgsql",
        .version = "1.0",
        .description = "PL/pgSQL procedural language",
        .is_given = true,
    },
    .{
        .name = unaccent.name,
        .version = "1.1",
        .description = "text search dictionary that removes accents",
        .functions = &.{
            .{ "unaccent", stable(unaccent.run, &.{ text, text }, 1, text) },
        },
    },
    .{
        .name = "uuid-ossp",
        .version = "1.1",
        .description = "generate universally unique identifiers (UUIDs)",
        .functions = &.{
            .{ "uuid_generate_v1", changing(uuid.ofTime, &.{}, 0, uuid_target) },
            .{ "uuid_generate_v1mc", changing(uuid.ofTime, &.{}, 0, uuid_target) },
            .{
                "uuid_generate_v3",
                fixed(uuid.ofName(Md5, 3), &.{ uuid_target, text }, uuid_target),
            },
            .{ "uuid_generate_v4", changing(uuid.random, &.{}, 0, uuid_target) },
            .{ "uuid_generate_v5", fixed(
                uuid.ofName(Sha1, 5),
                &.{ uuid_target, text },
                uuid_target,
            ) },
            .{ "uuid_nil", fixed(uuid.nil, &.{}, uuid_target) },
            .{ "uuid_ns_dns", fixed(uuid.namespace(.dns), &.{}, uuid_target) },
            .{ "uuid_ns_oid", fixed(uuid.namespace(.oid), &.{}, uuid_target) },
            .{ "uuid_ns_url", fixed(uuid.namespace(.url), &.{}, uuid_target) },
            .{ "uuid_ns_x500", fixed(uuid.namespace(.x500), &.{}, uuid_target) },
        },
    },
    .{
        .name = vector.name,
        .version = "0.8.1",
        .description = "vector data type and ivfflat and hnsw access methods",
        .functions = &vector.functions,
        .types = &.{ .of(.vector), .of(.halfvec) },
    },
};

const text: Target = .{ .column_type = .text };
const bytes: Target = .{ .column_type = .blob };
const boolean: Target = .{ .column_type = .boolean };
const real: Target = .{ .column_type = .real, .modifier = .{ .precision = 4 } };
const text_list: Target = .{ .column_type = .array, .modifier = .{ .element = .text } };
const integer: Target = .{ .column_type = .integer, .modifier = .{ .precision = 4 } };
const uuid_target: Target = .{ .column_type = .uuid };
/// There are two functions with this name, and a text that says nothing about its type is a text.
const text_or_bytes: Target = .{ .column_type = .untyped };

/// An operator of `pg_trgm` that depends on a setting.
fn comparing(comptime measure: trigram.Measure, comptime words: trigram.Words) Function {
    return changing(trigram.isSimilar(measure, words), &.{ text, text }, 2, boolean);
}

pub fn find(name: []const u8) ?*const Extension {
    return for (&all) |*extension| {
        if (std.mem.eql(u8, extension.name, name)) break extension;
    } else null;
}

pub fn isThere(catalog: *Catalog, extension: *const Extension) !bool {
    if (extension.is_given) return true;
    const entry = try catalog.getEntry(catalog.allocator, .extension, extension.name) orelse
        return false;
    catalog.allocator.free(entry);
    return true;
}

/// The catalog has the version of an extension, and behind a blank the schema of its functions if
/// that is not `public`.
pub fn schemaIn(entry: []const u8) []const u8 {
    return if (std.mem.cutScalar(u8, entry, ' ')) |parts| parts[1] else schema.public;
}

// ── Functions ────────────────────────

const Place = struct { extension: *const Extension, function: *const Function };

const places = names: {
    var pairs: []const struct { []const u8, Place } = &.{};
    for (&all) |*extension| for (extension.functions) |*entry| {
        const place: Place = .{ .extension = extension, .function = &entry[1] };
        pairs = pairs ++ .{.{ entry[0], place }};
    };
    break :names std.StaticStringMapWithEql(Place, std.ascii.eqlIgnoreCase).initComptime(pairs);
};

/// The function with this name in the catalog, if the database has its extension.
pub fn findFunction(catalog: *Catalog, full: []const u8) !?*const Function {
    const name = schema.split(full);
    const place = places.get(name.own) orelse return null;
    const gpa = catalog.allocator;
    const entry = try catalog.getEntry(gpa, .extension, place.extension.name) orelse return null;
    defer gpa.free(entry);
    return if (name.isIn(schemaIn(entry))) place.function else null;
}

/// The function with this name in the catalog of a database that has its extension.
pub fn functionNamed(full: []const u8) ?*const Function {
    return (places.get(schema.split(full).own) orelse return null).function;
}

/// Whether the database has an extension with this function.
pub fn hasFunction(catalog: *Catalog, full: []const u8) !bool {
    return try findFunction(catalog, full) != null or try findRowFunction(catalog, full) != null;
}

/// Whether the database has an extension with this function for triggers.
pub fn hasTrigger(catalog: *Catalog, full: []const u8) !bool {
    const name = schema.split(full);
    for (&all) |*extension| for (extension.triggers) |own| {
        if (!std.mem.eql(u8, own, name.own)) continue;
        const gpa = catalog.allocator;
        const entry = try catalog.getEntry(gpa, .extension, extension.name) orelse return false;
        defer gpa.free(entry);
        return name.isIn(schemaIn(entry));
    };
    return false;
}

fn findRowFunction(catalog: *Catalog, full: []const u8) !?*const RowFunction {
    const name = schema.split(full);
    const extension, const function = rowFunctionNamed(name.own) orelse return null;
    const gpa = catalog.allocator;
    const entry = try catalog.getEntry(gpa, .extension, extension.name) orelse return null;
    defer gpa.free(entry);
    return if (name.isIn(schemaIn(entry))) function else null;
}

fn rowFunctionNamed(name: []const u8) ?struct { *const Extension, *const RowFunction } {
    for (&all) |*extension| for (extension.row_functions) |*function| {
        if (std.ascii.eqlIgnoreCase(function.name, name)) return .{ extension, function };
    };
    return null;
}

/// What the parser calls a function with this name: the name itself, or that of a `RowFunction` if
/// the database has its extension.
pub fn nameInParser(parser: *Parser, full: []const u8) Parser.Error![]const u8 {
    if (rowFunctionNamed(schema.ownName(full)) == null) return full;
    const catalog = parser.catalog orelse {
        // The statement is read again with it.
        parser.names_own_type = true;
        return full;
    };
    const found = findRowFunction(catalog, full) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else full;
    return if (found) |function| function.own else full;
}

/// Whether `typing.zig` has to look at the calls of a function: its arguments have a type of an
/// extension.
pub fn isTyped(name: []const u8) bool {
    const place = places.get(schema.ownName(name)) orelse return false;
    return for (place.function.arguments) |*argument| {
        if (argument.column_type == .extended) break true;
    } else place.function.result.column_type == .extended;
}

/// The schema of an extension that the database has, or null. The caller owns it.
pub fn schemaNamed(catalog: *Catalog, gpa: Allocator, name: []const u8) !?[]const u8 {
    const entry = try catalog.getEntry(catalog.allocator, .extension, name) orelse return null;
    defer catalog.allocator.free(entry);
    return try gpa.dupe(u8, schemaIn(entry));
}

/// The extension that has a function with this name.
pub fn ofFunction(name: []const u8) ?*const Extension {
    return (places.get(name) orelse return null).extension;
}

/// The extension that has a type with this name.
pub fn ofType(name: []const u8) ?*const Extension {
    return for (&all) |*extension| {
        for (extension.types) |*own| if (std.mem.eql(u8, own.name, name)) return extension;
    } else null;
}

/// The type with this name in the catalog, if the database has its extension. A name without a
/// schema finds it wherever it is, as an operator of an extension.
pub fn findType(catalog: *Catalog, full: []const u8) !?ast.TypeName {
    const name = schema.split(full);
    const extension = ofType(name.own) orelse return null;
    const gpa = catalog.allocator;
    const entry = try catalog.getEntry(gpa, .extension, extension.name) orelse return null;
    defer gpa.free(entry);
    if (!name.isIn(schema.public) and !name.isIn(schemaIn(entry))) return null;
    return for (extension.types) |*own| {
        if (std.mem.eql(u8, own.name, name.own)) break own.type;
    } else null;
}

// ── Statements ───────────────────────

/// Behind `CREATE EXTENSION`.
pub fn parseCreate(parser: *Parser) Parser.Error!ast.ExtensionStmt {
    const if_not_exists = try parser.matchIfNotExists();
    var stmt: ast.ExtensionStmt.Create = .{
        .name = try parser.expectIdentifier(),
        .if_not_exists = if_not_exists,
    };
    _ = parser.match(.kw_with);
    while (true) {
        if (parser.matchWord("schema")) {
            stmt.schema = try parser.expectIdentifier();
        } else if (parser.matchWord("version")) {
            stmt.version = try parseVersion(parser);
        } else if (!parser.match(.kw_cascade)) break;
    }
    return .{ .create = stmt };
}

/// Behind `ALTER EXTENSION`.
pub fn parseAlter(parser: *Parser) Parser.Error!ast.ExtensionStmt {
    const name = try parser.expectIdentifier();
    const start = parser.peek();
    if (parser.match(.kw_update)) {
        const has_version = parser.match(.kw_to);
        const version = if (has_version) try parseVersion(parser) else null;
        return .{ .update = .{ .name = name, .version = version } };
    }
    if (parser.match(.kw_set) and parser.matchWord("schema")) {
        return .{ .move = .{ .name = name, .schema = try parser.expectIdentifier() } };
    }
    const why = "ALTER EXTENSION is only supported with UPDATE and SET SCHEMA";
    return parser.refuse(start, "0A000", why, .{});
}

fn parseVersion(parser: *Parser) Parser.Error![]const u8 {
    if (!parser.check(.string_literal)) return parser.expectIdentifier();
    return parser.stringText(parser.advance());
}

pub fn execute(
    db: *Database,
    arena: *ast.AstArena,
    stmt: *const ast.ExtensionStmt,
) EngineError![]const u8 {
    try db.checkWriteAllowed();
    switch (stmt.*) {
        .create => |*own| {
            try create(db, arena.allocator(), own);
            return "CREATE EXTENSION";
        },
        .update => |own| {
            const extension = try named(db, own.name);
            const version = own.version orelse extension.version;
            if (!std.mem.eql(u8, version, extension.version)) {
                const why = "extension \"{s}\" has no update path from version \"{s}\" to " ++
                    "version \"{s}\"";
                const args = .{ own.name, extension.version, version };
                return db.refuse("22023", own.name, why, args);
            }
            const why = "version \"{s}\" of extension \"{s}\" is already installed";
            try notice.tell(db, why, .{ version, own.name });
            return "ALTER EXTENSION";
        },
        .move => |own| {
            try move(db, arena, own.name, own.schema);
            return "ALTER EXTENSION";
        },
        .drop => |*own| {
            try drop(db, arena, own);
            return "DROP EXTENSION";
        },
    }
}

/// The extension of the database with this name, or an error.
pub fn named(db: *Database, name: []const u8) EngineError!*const Extension {
    if (find(name)) |extension| {
        const is_there = isThere(&db.catalog, extension) catch |err|
            return Database.catalogError(err);
        if (is_there) return extension;
    }
    return db.refuse("42704", name, "extension \"{s}\" does not exist", .{name});
}

/// The functions would have to get their new names in all that calls them.
fn move(
    db: *Database,
    arena: *ast.AstArena,
    name: []const u8,
    wanted: []const u8,
) EngineError!void {
    const extension = try named(db, name);
    const gpa = arena.allocator();
    const old = try schemaOf(db, gpa, extension);
    try schema.checkThere(db, wanted);
    if (std.mem.eql(u8, old, wanted)) return;
    if (extension.is_given) {
        const why = "extension \"{s}\" is a part of Silica and cannot get another schema";
        return db.refuse("0A000", name, why, .{name});
    }
    var others: Dependents = .{ .db = db, .arena = arena };
    try addDependents(&others, gpa, extension, old);
    if (!others.isEmpty()) {
        const why = "something in the database needs extension \"{s}\"";
        return db.refuse("0A000", name, why, .{name});
    }
    try checkNames(db, gpa, extension, wanted);
    try relation.dropOfExtension(db, arena, name, try viewsOf(gpa, extension, old), false);
    try store(db, gpa, extension, wanted);
    try createViews(db, gpa, extension, wanted);
}

/// The schema of the functions of an extension that the database has.
fn schemaOf(db: *Database, arena: Allocator, extension: *const Extension) EngineError![]const u8 {
    if (extension.is_given) return schema.own;
    const entry = db.catalog.getEntry(arena, .extension, extension.name) catch |err|
        return Database.catalogError(err);
    return schemaIn(entry.?);
}

fn store(
    db: *Database,
    arena: Allocator,
    extension: *const Extension,
    wanted: []const u8,
) EngineError!void {
    const entry = if (std.mem.eql(u8, wanted, schema.public))
        extension.version
    else
        try std.mem.join(arena, " ", &.{ extension.version, wanted });
    db.catalog.setEntry(.extension, extension.name, entry) catch |err|
        return Database.catalogError(err);
}

/// A function of a user must not have one of the names.
fn checkNames(
    db: *Database,
    arena: Allocator,
    extension: *const Extension,
    wanted: []const u8,
) EngineError!void {
    for (extension.functions) |entry| {
        const name = try schema.join(arena, wanted, entry[0]);
        const has_own = db.catalog.functionExists(name) catch |err|
            return Database.catalogError(err);
        if (!has_own) continue;
        const why = "function \"{s}\" already exists with same argument types";
        return db.refuse("42723", entry[0], why, .{entry[0]});
    }
    for (extension.row_functions) |*function| {
        const name = try schema.join(arena, wanted, function.name);
        const has_own = db.catalog.functionExists(name) catch |err|
            return Database.catalogError(err);
        if (!has_own) continue;
        const why = "function \"{s}\" already exists with same argument types";
        return db.refuse("42723", function.name, why, .{function.name});
    }
    for (extension.triggers) |function| {
        const name = try schema.join(arena, wanted, function);
        const has_own = db.catalog.functionExists(name) catch |err|
            return Database.catalogError(err);
        if (!has_own) continue;
        const why = "function \"{s}\" already exists with same argument types";
        return db.refuse("42723", function, why, .{function});
    }
    for (extension.types) |*own| {
        const name = try schema.join(arena, wanted, own.name);
        if (!try enum_type.exists(db, name)) continue;
        return db.refuse("42710", own.name, "type \"{s}\" already exists", .{own.name});
    }
}

fn create(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.ExtensionStmt.Create,
) EngineError!void {
    const name = stmt.name;
    const extension = find(name) orelse {
        const err = db.refuse("0A000", name, "extension \"{s}\" is not available", .{name});
        const others = "Silica has btree_gin, btree_gist, citext, hstore, moddatetime, " ++
            "pg_stat_statements, pg_trgm, pgcrypto, unaccent, uuid-ossp and vector, and " ++
            "PL/pgSQL without one.";
        db.detail.explain(others, .{});
        return err;
    };
    const is_there = isThere(&db.catalog, extension) catch |err|
        return Database.catalogError(err);
    if (is_there) {
        const why = "extension \"{s}\" already exists";
        if (!stmt.if_not_exists) return db.refuse("42710", name, why, .{name});
        return notice.skip(db, "42710", why, .{name});
    }
    const wanted = stmt.schema orelse try schema.firstOf(db) orelse
        return db.refuse("3F000", "", "no schema has been selected to create in", .{});
    try schema.checkThere(db, wanted);
    const version = stmt.version orelse extension.version;
    if (!std.mem.eql(u8, version, extension.version)) {
        const why = "extension \"{s}\" has no installation script nor update path for " ++
            "version \"{s}\"";
        return db.refuse("22023", name, why, .{ name, version });
    }
    try checkNames(db, arena, extension, wanted);
    try store(db, arena, extension, wanted);
    try createViews(db, arena, extension, wanted);
}

fn createViews(
    db: *Database,
    arena: Allocator,
    extension: *const Extension,
    wanted: []const u8,
) EngineError!void {
    for (extension.views) |*view| {
        const name = try quoted(arena, wanted, view.name);
        for ([_][3][]const u8{
            .{ "CREATE VIEW ", " AS ", view.query },
            .{ "GRANT SELECT ON ", " TO PUBLIC", "" },
        }) |parts| {
            const sql = try std.mem.concat(arena, u8, &.{ parts[0], name, parts[1], parts[2] });
            var result = try db.execSQLUnlocked(sql);
            result.close(db.allocator);
        }
    }
}

/// `"extensions".pg_stat_statements`, as a statement has it.
fn quoted(arena: Allocator, wanted: []const u8, own: []const u8) Allocator.Error![]const u8 {
    var text_of_name: std.Io.Writer.Allocating = .init(arena);
    const out = &text_of_name.writer;
    tokenizer.writeName(out, wanted) catch return error.OutOfMemory;
    out.writeByte('.') catch return error.OutOfMemory;
    tokenizer.writeName(out, own) catch return error.OutOfMemory;
    return text_of_name.written();
}

/// The extension that a view with this name in the catalog came with, or null.
pub fn ofView(catalog: *Catalog, full: []const u8) !?*const Extension {
    const name = schema.split(full);
    for (&all) |*extension| for (extension.views) |*view| {
        if (!std.mem.eql(u8, view.name, name.own)) continue;
        const gpa = catalog.allocator;
        const entry = try catalog.getEntry(gpa, .extension, extension.name) orelse return null;
        defer gpa.free(entry);
        return if (name.isIn(schemaIn(entry))) extension else null;
    };
    return null;
}

/// The privileges of a view that an extension has just brought.
pub fn firstPrivileges(arena: Allocator, owner: []const u8) Allocator.Error!privilege.List {
    var list: privilege.List = try .initial(arena, .table, owner);
    try list.give(arena, privilege.everybody, .initOne(.select), false);
    return list;
}

/// The names of its views in the catalog.
fn viewsOf(
    arena: Allocator,
    extension: *const Extension,
    own_schema: []const u8,
) Allocator.Error![]const []const u8 {
    const names = try arena.alloc([]const u8, extension.views.len);
    for (names, extension.views) |*name, *view| {
        name.* = try schema.join(arena, own_schema, view.name);
    }
    return names;
}

/// Adds what calls the functions of an extension or has its type.
fn addDependents(
    others: *Dependents,
    gpa: Allocator,
    extension: *const Extension,
    own_schema: []const u8,
) EngineError!void {
    for (extension.functions) |*entry| {
        const name = try schema.join(gpa, own_schema, entry[0]);
        try others.addCallsOf(name, try signOf(gpa, entry));
    }
    for (extension.row_functions) |*function| {
        try others.addCallsOf(function.own, function.sign);
    }
    for (extension.types) |*own| try others.addOfType(own.name);
    if (extension.triggers.len == 0) return;
    const triggers = others.db.catalog.listTriggers(gpa) catch |err|
        return Database.catalogError(err);
    for (triggers) |trigger| {
        if (trigger.action != .function) continue;
        for (extension.triggers) |function| {
            const name = try schema.join(gpa, own_schema, function);
            if (!std.mem.eql(u8, trigger.action.function.name, name)) continue;
            const sign = try std.fmt.allocPrint(gpa, "{s}()", .{function});
            try others.addText(.{ .trigger = trigger }, sign);
        }
    }
}

pub fn drop(db: *Database, arena: *ast.AstArena, stmt: *const ast.DropStmt) EngineError!void {
    const gpa = arena.allocator();
    var going: std.ArrayList(*const Extension) = .empty;
    var names: std.ArrayList([]const u8) = .empty;
    for (stmt.names) |name| {
        const extension = named(db, name) catch |err| {
            if (!stmt.if_exists or err != error.AnalysisError) return err;
            db.detail = .{};
            try notice.skip(db, "00000", "extension \"{s}\" does not exist", .{name});
            continue;
        };
        if (extension.is_given) {
            const why = "extension \"{s}\" is a part of Silica and cannot be dropped";
            return db.refuse("0A000", name, why, .{name});
        }
        if (std.mem.findScalar(*const Extension, going.items, extension) != null) continue;
        try going.append(gpa, extension);
        try names.append(gpa, name);
    }
    var others: Dependents = .{ .db = db, .arena = arena };
    for (going.items) |extension| {
        try others.addIndexesOf(extension.name);
        if (std.mem.eql(u8, extension.name, "pg_trgm")) try others.addOperatorsOf();
        try addDependents(&others, gpa, extension, try schemaOf(db, gpa, extension));
    }
    try others.dropOrRefuse("extension", names.items, stmt.cascade);
    for (going.items) |extension| {
        const views = try viewsOf(gpa, extension, try schemaOf(db, gpa, extension));
        try relation.dropOfExtension(db, arena, extension.name, views, stmt.cascade);
    }
    for (names.items) |name| {
        db.catalog.describe(&.{ .kind = .extension, .name = name }, "") catch |err|
            return Database.catalogError(err);
        db.catalog.removeEntry(.extension, name) catch |err| return Database.catalogError(err);
    }
}

/// The function for an operator, with its schema, if the database has the extension that it comes
/// with.
pub fn operatorFunction(catalog: *Catalog, arena: Allocator, own_name: []const u8) !?[]const u8 {
    const place = places.get(own_name) orelse return null;
    const entry = try catalog.getEntry(arena, .extension, place.extension.name) orelse return null;
    return try schema.join(arena, schemaIn(entry), own_name);
}

/// `digest(text,text)`
fn signOf(gpa: Allocator, entry: *const Entry) Allocator.Error![]const u8 {
    const name, const function = .{ entry[0], &entry[1] };
    var sign: std.ArrayList(u8) = .empty;
    try sign.print(gpa, "{s}(", .{name});
    for (function.arguments, 0..) |argument, i| {
        const own = if (argument.column_type == .untyped)
            text
        else if (argument.column_type == .extended and argument.extendedKind() == null)
            extended.Kind.vector.target(0)
        else
            argument;
        const shown = try std.ascii.allocLowerString(gpa, try dump.typeText(gpa, own));
        try sign.print(gpa, "{s}{s}", .{ if (i > 0) "," else "", shown });
    }
    try sign.append(gpa, ')');
    return sign.items;
}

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
const EngineError = @import("engine.zig").EngineError;
const notice = @import("notice.zig");
const Parser = @import("parser.zig").Parser;
const system_function = @import("system_function.zig");
const changing = system_function.changing;
const fixed = system_function.fixed;
const Function = system_function.Function;
const Target = @import("cast.zig").Target;
const uuid = @import("uuid_function.zig");

pub const Extension = struct {
    name: []const u8,
    version: []const u8,
    description: []const u8,
    /// Whether each database has it from the start.
    is_given: bool = false,
    functions: []const Entry = &.{},
};

const Entry = struct { []const u8, Function };

/// In the order of their names.
pub const all = [_]Extension{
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
        .name = "plpgsql",
        .version = "1.0",
        .description = "PL/pgSQL procedural language",
        .is_given = true,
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
};

const text: Target = .{ .column_type = .text };
const bytes: Target = .{ .column_type = .blob };
const integer: Target = .{ .column_type = .integer, .modifier = .{ .precision = 4 } };
const uuid_target: Target = .{ .column_type = .uuid };
/// There are two functions with this name, and a text that says nothing about its type is a text.
const text_or_bytes: Target = .{ .column_type = .untyped };

pub fn find(name: []const u8) ?*const Extension {
    return for (&all) |*extension| {
        if (std.mem.eql(u8, extension.name, name)) break extension;
    } else null;
}

pub fn isThere(catalog: *Catalog, extension: *const Extension) !bool {
    if (extension.is_given) return true;
    const version = try catalog.getEntry(catalog.allocator, .extension, extension.name) orelse
        return false;
    catalog.allocator.free(version);
    return true;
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

/// The function with this name, if the database has its extension.
pub fn findFunction(catalog: *Catalog, name: []const u8) !?*const Function {
    const place = places.get(name) orelse return null;
    return if (try isThere(catalog, place.extension)) place.function else null;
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
            try create(db, own);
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
            _ = try named(db, own.name);
            try checkSchema(db, own.schema);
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

fn checkSchema(db: *Database, name: []const u8) EngineError!void {
    if (std.mem.eql(u8, name, "public")) return;
    return db.refuse("3F000", name, "schema \"{s}\" does not exist", .{name});
}

fn create(db: *Database, stmt: *const ast.ExtensionStmt.Create) EngineError!void {
    const name = stmt.name;
    const extension = find(name) orelse {
        const err = db.refuse("0A000", name, "extension \"{s}\" is not available", .{name});
        db.detail.explain("Silica has uuid-ossp and pgcrypto, and PL/pgSQL without one.", .{});
        return err;
    };
    const is_there = isThere(&db.catalog, extension) catch |err|
        return Database.catalogError(err);
    if (is_there) {
        const why = "extension \"{s}\" already exists";
        if (!stmt.if_not_exists) return db.refuse("42710", name, why, .{name});
        return notice.tell(db, why ++ ", skipping", .{name});
    }
    if (stmt.schema) |schema| try checkSchema(db, schema);
    const version = stmt.version orelse extension.version;
    if (!std.mem.eql(u8, version, extension.version)) {
        const why = "extension \"{s}\" has no installation script nor update path for " ++
            "version \"{s}\"";
        return db.refuse("22023", name, why, .{ name, version });
    }
    for (extension.functions) |entry| {
        const has_own = db.catalog.functionExists(entry[0]) catch |err|
            return Database.catalogError(err);
        if (!has_own) continue;
        const why = "function \"{s}\" already exists with same argument types";
        return db.refuse("42723", entry[0], why, .{entry[0]});
    }
    db.catalog.setEntry(.extension, name, extension.version) catch |err|
        return Database.catalogError(err);
}

fn drop(db: *Database, arena: *ast.AstArena, stmt: *const ast.DropStmt) EngineError!void {
    const gpa = arena.allocator();
    var going: std.ArrayList(*const Extension) = .empty;
    var names: std.ArrayList([]const u8) = .empty;
    for (stmt.names) |name| {
        const extension = named(db, name) catch |err| {
            if (!stmt.if_exists or err != error.AnalysisError) return err;
            db.detail = .{};
            try notice.tell(db, "extension \"{s}\" does not exist, skipping", .{name});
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
    for (going.items) |extension| for (extension.functions) |*entry| {
        try others.addCallsOf(entry[0], try signOf(gpa, entry));
    };
    try others.dropOrRefuse("extension", names.items, stmt.cascade);
    for (names.items) |name| {
        db.catalog.describe(&.{ .kind = .extension, .name = name }, "") catch |err|
            return Database.catalogError(err);
        db.catalog.removeEntry(.extension, name) catch |err| return Database.catalogError(err);
    }
}

/// `digest(text,text)`
fn signOf(gpa: Allocator, entry: *const Entry) Allocator.Error![]const u8 {
    const name, const function = .{ entry[0], &entry[1] };
    var sign: std.ArrayList(u8) = .empty;
    try sign.print(gpa, "{s}(", .{name});
    for (function.arguments, 0..) |argument, i| {
        const own = if (argument.column_type == .untyped) text else argument;
        const shown = try std.ascii.allocLowerString(gpa, try dump.typeText(gpa, own));
        try sign.print(gpa, "{s}{s}", .{ if (i > 0) "," else "", shown });
    }
    try sign.append(gpa, ')');
    return sign.items;
}

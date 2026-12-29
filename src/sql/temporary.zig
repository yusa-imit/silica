//! What a session has for itself: CREATE TEMP TABLE, TEMP VIEW and TEMP SEQUENCE.
//!
//! Each session has a schema for these, `pg_temp_1` for one of them, which statements also call
//! `pg_temp`. A name without a schema is looked for there before all others. The rows are in the
//! file of the database like those of other tables, but nobody else can use them, and they go when
//! the session ends.
//!
//! A session that could not take its things back, because the process ended, leaves its schema
//! behind. The next session that makes something temporary drops it. Until then, `Own.mark` keeps a
//! session with the same place from taking it for its own.

const std = @import("std");
const Allocator = std.mem.Allocator;

const access = @import("access.zig");
const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const Database = @import("engine.zig").Database;
const EngineError = @import("engine.zig").EngineError;
const foreign_key = @import("foreign_key.zig");
const log = std.log.scoped(.temporary);
const notice = @import("notice.zig");
const Parser = @import("parser.zig").Parser;
const relation = @import("relation.zig");
const schema = @import("schema.zig");
const Token = @import("tokenizer.zig").Token;

/// The name of the schema of the session that asks.
pub const alias = "pg_temp";
const prefix = "pg_temp_";

/// The temporary schema of a session.
pub const Own = struct {
    /// Empty if the catalog has no session.
    name: []const u8 = "",
    /// What the entry of the schema has in the catalog if this session has made it. Null if it has
    /// made none yet.
    mark: ?Mark = null,

    const Mark = [32]u8;
};

/// The name of the schema for a session with this place, see `Session.place`.
pub fn nameFor(gpa: Allocator, place: u32) Allocator.Error![]const u8 {
    return std.fmt.allocPrint(gpa, prefix ++ "{d}", .{place});
}

/// Whether something with this name in the catalog is in a temporary schema of any session.
pub fn isName(full: []const u8) bool {
    return isSchema(schema.split(full).schema);
}

pub fn isSchema(name: []const u8) bool {
    const place = std.mem.cutPrefix(u8, name, prefix) orelse return false;
    if (place.len == 0) return false;
    return for (place) |byte| {
        if (!std.ascii.isDigit(byte)) break false;
    } else true;
}

test isName {
    try std.testing.expect(isName("pg_temp_1.t"));
    try std.testing.expect(isName("pg_temp_12.a.b"));
    for ([_][]const u8{ "t", "public.t", "pg_temp.t", "pg_temp_.t", "pg_temp_a.t" }) |name| {
        try std.testing.expect(!isName(name));
    }
}

/// The schema where a name can be, if the session has made it. Also null if the catalog cannot be
/// read, which the statement finds out by itself.
pub fn schemaOf(catalog: *Catalog, path: *const schema.Path) ?[]const u8 {
    if (!path.has_temporary) return null;
    return if (isThere(catalog) catch false) catalog.temporary.name else null;
}

/// Whether the schema is there and of this session.
pub fn isThere(catalog: *Catalog) !bool {
    const mark = catalog.temporary.mark orelse return false;
    const gpa = catalog.allocator;
    const entry = try catalog.getEntry(gpa, .schema, catalog.temporary.name) orelse return false;
    defer gpa.free(entry);
    return std.mem.eql(u8, entry, &mark);
}

// ── What the parser asks ──

/// The schema that `pg_temp` means. It may not be there yet.
pub fn schemaFor(parser: *Parser) Parser.Error![]const u8 {
    const catalog = parser.catalog orelse {
        parser.names_own_type = true;
        return alias;
    };
    return if (catalog.temporary.name.len > 0) catalog.temporary.name else alias;
}

/// The same one, or null if it is not there.
pub fn madeSchema(parser: *Parser) Parser.Error!?[]const u8 {
    const catalog = parser.catalog orelse {
        parser.names_own_type = true;
        return null;
    };
    const is_there = isThere(catalog) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else error.ParseFailed;
    return if (is_there) catalog.temporary.name else null;
}

/// Refuses the name of a temporary schema that another session has made. That can also be one with
/// the place of this session, if its process has ended and nobody has dropped it yet.
pub fn checkOwner(parser: *Parser, token: Token, name: []const u8) Parser.Error!void {
    if (!parser.path.is_of_session or !isSchema(name)) return;
    const made = try madeSchema(parser);
    if (parser.catalog == null) return;
    if (made) |own| if (std.mem.eql(u8, name, own)) return;
    if (!try schema.isThere(parser, name)) return; // The caller says what is not there.
    const text = "cannot access temporary tables of other sessions";
    return parser.refuse(token, "0A000", text, .{});
}

/// What comes behind ON, in CREATE TEMP TABLE.
pub fn parseOnCommit(parser: *Parser) Parser.Error!?ast.OnCommit {
    if (!parser.check(.kw_on) or !parser.checkAhead(.kw_commit, 1)) return null;
    parser.pos += 2;
    const token = parser.peek();
    if (parser.match(.kw_drop)) return .drop;
    if (parser.match(.kw_delete)) {
        if (parser.match(.kw_rows)) return .delete_rows;
    } else if (parser.matchWord("preserve")) {
        if (parser.match(.kw_rows)) return .preserve_rows;
    }
    return parser.refuse(token, "42601", "expected PRESERVE ROWS, DELETE ROWS or DROP", .{});
}

// ── Statements ──

/// Makes the schema of the session if a statement needs it.
pub fn prepare(db: *Database, arena: *ast.AstArena, stmt: *const ast.Stmt) EngineError!void {
    const own = &db.catalog.temporary;
    const name = newName(stmt) orelse return;
    if (own.name.len == 0 or !schema.split(name).isIn(own.name)) return;
    if (db.isRestricted()) {
        const text = "cannot create temporary table within security-restricted operation";
        return access.refuse(db, name, text, .{});
    }
    if (isThere(&db.catalog) catch |err| return Database.catalogError(err)) return;
    try db.checkWriteAllowed();
    try clean(db, arena);
    if (own.mark == null) {
        var bytes: [16]u8 = undefined;
        db.io.random(&bytes);
        own.mark = std.fmt.bytesToHex(bytes, .lower);
        db.catalog.path.has_temporary = true;
    }
    db.catalog.setEntry(.schema, own.name, &own.mark.?) catch |err|
        return Database.catalogError(err);
}

fn newName(stmt: *const ast.Stmt) ?[]const u8 {
    return switch (stmt.*) {
        .create_table => |*own| own.name,
        .create_view => |*own| own.name,
        .create_sequence => |*own| own.name,
        .create_type => |*own| own.name,
        .create_domain => |*own| own.name,
        .create_function => |*own| own.name,
        else => null,
    };
}

/// Drops what sessions have left behind that are not there any more.
fn clean(db: *Database, arena: *ast.AstArena) EngineError!void {
    const entries = db.catalog.listEntries(arena.allocator(), .schema) catch |err|
        return Database.catalogError(err);
    for (entries) |entry| {
        if (!isSchema(entry.name)) continue;
        const is_own = std.mem.eql(u8, entry.name, db.catalog.temporary.name);
        const place = std.fmt.parseInt(u32, entry.name[prefix.len..], 10) catch continue;
        if (!is_own and db.advisory_locks.locks.isPlaceTaken(db.io, place)) continue;
        try dropSchema(db, arena, entry.name);
    }
}

fn dropSchema(db: *Database, arena: *ast.AstArena, name: []const u8) EngineError!void {
    const outer = db.notices.is_quiet;
    defer db.notices.is_quiet = outer;
    db.notices.is_quiet = true;
    try schema.dropMembers(db, arena, name);
    db.catalog.dropSchema(name) catch |err| return Database.catalogError(err);
}

/// DISCARD TEMP.
pub fn discard(db: *Database, arena: *ast.AstArena) EngineError!void {
    const is_there = isThere(&db.catalog) catch |err| return Database.catalogError(err);
    if (is_there) try dropSchema(db, arena, db.catalog.temporary.name);
}

/// The session ends. What it cannot drop now stays for the next one.
pub fn leave(db: *Database) void {
    if (db.catalog.temporary.mark == null) return;
    db.advisory_locks.forgetWishes();
    var result = db.execSQL("DISCARD TEMP") catch |err| {
        log.debug("cannot drop {s}: {t}", .{ db.catalog.temporary.name, err });
        return;
    };
    result.close(db.allocator);
}

/// Refuses SET SCHEMA into a temporary schema or out of one.
pub fn checkMove(db: *Database, old_name: []const u8, new_name: []const u8) EngineError!void {
    if (!isName(old_name) and !isName(new_name)) return;
    return db.refuse("0A000", "", "cannot move objects into or out of temporary schemas", .{});
}

// ── ON COMMIT ──

/// Notes what CREATE TABLE says about the end of the transactions.
pub fn noteOnCommit(db: *Database, stmt: *const ast.CreateTableStmt) EngineError!void {
    const action = stmt.on_commit orelse return;
    if (action == .preserve_rows) return;
    db.catalog.setEntry(.on_commit, stmt.name, @tagName(action)) catch |err|
        return Database.catalogError(err);
}

/// Refuses ON COMMIT for a table that is not temporary.
pub fn checkOnCommit(db: *Database, stmt: *const ast.CreateTableStmt) EngineError!void {
    if (stmt.on_commit == null or isName(stmt.name)) return;
    return db.refuse("42P16", "", "ON COMMIT can only be used on temporary tables", .{});
}

/// Before a transaction that has changed something is committed.
pub fn endTransaction(db: *Database) EngineError!void {
    if (!(isThere(&db.catalog) catch |err| return Database.catalogError(err))) return;
    var arena: ast.AstArena = .init(db.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    const entries = db.catalog.listEntries(gpa, .on_commit) catch |err|
        return Database.catalogError(err);
    var dropped: std.ArrayList([]const u8) = .empty;
    var emptied: std.ArrayList([]const u8) = .empty;
    for (entries) |entry| {
        if (!schema.split(entry.name).isIn(db.catalog.temporary.name)) continue;
        const action = std.meta.stringToEnum(ast.OnCommit, entry.value) orelse continue;
        const names = if (action == .drop) &dropped else &emptied;
        try names.append(gpa, entry.name);
    }
    const outer = db.notices.is_quiet;
    defer db.notices.is_quiet = outer;
    db.notices.is_quiet = true;
    if (dropped.items.len > 0) {
        try relation.drop(db, &arena, .table, &.{ .names = dropped.items, .cascade = true });
    }
    if (emptied.items.len > 0) try empty(db, emptied.items);
}

fn empty(db: *Database, names: []const []const u8) EngineError!void {
    foreign_key.checkTruncate(db, names) catch |err| {
        if (err != error.DependentObjects) return err;
        const why = "unsupported ON COMMIT and foreign key combination";
        return db.refuse("0A000", "", why, .{});
    };
    for (names) |name| db.truncateTable(name) catch |err| return Database.catalogError(err);
}

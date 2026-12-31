//! ALTER ROLE ... SET and ALTER DATABASE ... SET: settings that the sessions of a role, or all
//! sessions, begin with. The catalog has them as texts such as `search_path=app, public`, which is
//! also how PostgreSQL shows them in `pg_db_role_setting`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Catalog = @import("catalog.zig").Catalog;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const Parser = @import("parser.zig").Parser;
const Error = Parser.Error;
const role = @import("role.zig");
const tokenizer = @import("tokenizer.zig");

const log = std.log.scoped(.silica);

/// For which sessions settings are.
pub const Place = struct {
    /// Empty for all roles.
    role: []const u8 = "",
    /// ALTER DATABASE and IN DATABASE. There is only one, but these settings win.
    is_of_database: bool = false,

    /// Its name in the catalog, where no name of a role has the mark.
    fn key(self: *const Place, arena: Allocator) Allocator.Error![]const u8 {
        const end = if (self.is_of_database) &[_]u8{ mark, 'd' } else "";
        return std.mem.concat(arena, u8, &.{ self.role, end });
    }

    fn ofKey(text: []const u8) Place {
        const end = std.mem.findScalar(u8, text, mark);
        return .{ .role = text[0 .. end orelse text.len], .is_of_database = end != null };
    }
};

/// Stands in no text of a statement, so it can also separate the settings.
const mark = 0;

// ── Reading the statement ──

/// The rest of ALTER ROLE, or null if it is about something else. Without a name, it is ALTER ROLE
/// ALL.
pub fn parse(parser: *Parser, name: ?[]const u8) Error!?ast.Stmt {
    const has_database = parser.matchWords(&.{ "in", "database" });
    const database = if (has_database) try parser.expectIdentifier() else null;
    const change = try parseChange(parser) orelse {
        if (name != null and database == null) return null;
        try parser.addError(parser.peek(), "expected SET or RESET");
        return error.ParseFailed;
    };
    return .{ .stored_setting = .{ .role = name, .database = database, .change = change } };
}

const Change = ast.SettingChange;

/// SET or RESET, or null for another word.
pub fn parseChange(parser: *Parser) Error!?Change {
    if (parser.check(.kw_reset)) return .{ .reset = (try parser.parseReset()).parameter };
    if (!parser.check(.kw_set)) return null;
    const token = parser.tokens[@min(parser.pos + 1, parser.tokens.len - 1)];
    var end: u32 = 2;
    while (parser.checkAhead(.dot, end)) end += 2;
    if (parser.checkAhead(.kw_from, end) and parser.wordsAhead(&.{"current"}, end + 1)) {
        _ = parser.advance();
        const name = try parser.parseSettingName("expected the name of a setting after SET");
        parser.pos += 2;
        return .{ .from_current = name };
    }
    const stmt = try parser.parseSet();
    if (stmt == .set and !stmt.set.is_local) return .{ .set = stmt.set };
    try parser.addError(token, "expected the name of a setting after SET");
    return error.ParseFailed;
}

// ── The statement ──

pub fn execute(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.StoredSettingStmt,
) EngineError!void {
    if (stmt.role) |name| {
        try role.checkMayChange(db, name);
        try role.checkThere(db, name);
    }
    const place: Place = .{
        .role = stmt.role orelse "",
        // A client can give any name when it connects, and there is only one database.
        .is_of_database = stmt.database != null,
    };
    const old = try ofPlace(db, arena, &place);
    try store(db, arena, &place, try changed(db, arena, old, &stmt.change));
}

/// The settings after SET or RESET.
pub fn changed(
    db: *Database,
    arena: Allocator,
    old: []const []const u8,
    change: *const Change,
) EngineError![]const []const u8 {
    const name, const value = switch (change.*) {
        .reset => |name| .{ name orelse return &.{}, null },
        .set => |*set| .{ set.parameter, set.value },
        .from_current => |name| .{ name, db.settingValue(name) orelse
            return db.unknownSetting(name) },
    };
    var settings: std.ArrayList([]const u8) = .empty;
    try settings.appendSlice(arena, old);
    const known = for (settings.items, 0..) |text, i| {
        if (std.ascii.eqlIgnoreCase(split(text).name, name)) break i;
    } else null;
    const wanted = value orelse {
        // One that a later version does not know any more can go too.
        const place = known orelse {
            if (db.config.find(name) == null and !isCustom(name)) return db.unknownSetting(name);
            return old;
        };
        _ = settings.orderedRemove(place);
        return settings.items;
    };
    const own_name = try db.checkSettingValue(name, wanted);
    const text = try std.mem.concat(arena, u8, &.{ own_name, "=", wanted });
    if (known) |place| settings.items[place] = text else try settings.append(arena, text);
    return settings.items;
}

/// A setting of an application, such as `app.user_id`.
pub fn isCustom(name: []const u8) bool {
    return std.mem.findScalar(u8, name, '.') != null;
}

pub const Setting = struct { name: []const u8, value: []const u8 };

pub fn split(text: []const u8) Setting {
    const name, const value = std.mem.cutScalar(u8, text, '=') orelse .{ text, "" };
    return .{ .name = name, .value = value };
}

/// `app.user_id` stays as it is, because it is no name with a dot in it.
pub fn writeName(out: *std.Io.Writer, name: []const u8) std.Io.Writer.Error!void {
    var parts = std.mem.splitScalar(u8, name, '.');
    var is_first = true;
    while (parts.next()) |part| {
        if (!is_first) try out.writeByte('.');
        is_first = false;
        try tokenizer.writeName(out, part);
    }
}

fn store(
    db: *Database,
    arena: Allocator,
    place: *const Place,
    settings: []const []const u8,
) EngineError!void {
    const key = try place.key(arena);
    const outcome = if (settings.len == 0)
        db.catalog.removeEntry(.setting, key)
    else
        db.catalog.setEntry(.setting, key, try std.mem.join(arena, &.{mark}, settings));
    outcome catch |err| return Database.catalogError(err);
}

// ── What is stored ──

pub fn settingsOf(
    catalog: *Catalog,
    arena: Allocator,
    place: *const Place,
) ![]const []const u8 {
    const entry = try catalog.getEntry(arena, .setting, try place.key(arena));
    return read(arena, entry orelse return &.{});
}

fn ofPlace(
    db: *Database,
    arena: Allocator,
    place: *const Place,
) EngineError![]const []const u8 {
    return settingsOf(&db.catalog, arena, place) catch |err| Database.catalogError(err);
}

fn read(arena: Allocator, record: []const u8) Allocator.Error![]const []const u8 {
    var settings: std.ArrayList([]const u8) = .empty;
    var parts = std.mem.splitScalar(u8, record, mark);
    while (parts.next()) |part| try settings.append(arena, part);
    return settings.items;
}

pub const Stored = struct { place: Place, settings: []const []const u8 };

pub fn all(catalog: *Catalog, arena: Allocator) ![]const Stored {
    const entries = try catalog.listEntries(arena, .setting);
    const list = try arena.alloc(Stored, entries.len);
    for (list, entries) |*own, *entry| {
        own.* = .{ .place = .ofKey(entry.name), .settings = try read(arena, entry.value) };
    }
    return list;
}

/// The settings of a role go with it to another name, or go away with it.
pub fn moveRole(
    db: *Database,
    arena: Allocator,
    old_name: []const u8,
    new_name: ?[]const u8,
) EngineError!void {
    for ([_]bool{ false, true }) |is_of_database| {
        const old: Place = .{ .role = old_name, .is_of_database = is_of_database };
        const settings = try ofPlace(db, arena, &old);
        if (settings.len == 0) continue;
        try store(db, arena, &old, &.{});
        const name = new_name orelse continue;
        try store(db, arena, &.{ .role = name, .is_of_database = is_of_database }, settings);
    }
}

// ── A new session ──

/// Gives a session what is stored for its user and for all. As in PostgreSQL, what counts for fewer
/// sessions wins. A value that is no good any more changes nothing.
pub fn apply(db: *Database, arena: Allocator, user: []const u8) EngineError!void {
    var chosen: ?[]const u8 = null;
    for ([_]Place{
        .{},
        .{ .is_of_database = true },
        .{ .role = user },
        .{ .role = user, .is_of_database = true },
    }) |place| for (try ofPlace(db, arena, &place)) |text| {
        const setting = split(text);
        if (std.mem.eql(u8, setting.name, "role")) {
            chosen = setting.value;
            continue;
        }
        db.config.setInitial(setting.name, setting.value) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            log.warn("{s} stays as it is: {t}", .{ setting.name, err });
        };
    };
    const name = chosen orelse return;
    if (std.mem.eql(u8, name, "none")) return;
    if (!try role.exists(db, name) or !try role.isReached(db, arena, user, name)) {
        return log.warn("{s} cannot begin with the role {s}", .{ user, name });
    }
    try db.beginWithRole(name);
}

const testing = std.testing;

test "the key of a place" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    for ([_]Place{
        .{},
        .{ .is_of_database = true },
        .{ .role = "ann" },
        .{ .role = "ann", .is_of_database = true },
    }) |place| {
        try testing.expectEqualDeep(place, Place.ofKey(try place.key(arena.allocator())));
    }
}

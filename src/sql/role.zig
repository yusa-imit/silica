//! CREATE ROLE and its like, and who belongs to whom. Without a login, every session has the same
//! user, who may do everything. A server that asks for passwords takes only clients that know the
//! one of a role, see `Login`. What such a role may do, `access.zig` knows.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const access = @import("access.zig");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Catalog = @import("catalog.zig").Catalog;
const default_privilege = @import("default_privilege.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const grant = @import("grant.zig");
const notice = @import("notice.zig");
const ownership = @import("ownership.zig");
const policy = @import("policy.zig");
const Parser = @import("parser.zig").Parser;
const Error = Parser.Error;
const Token = @import("tokenizer.zig").Token;
const predefined_role = @import("predefined_role.zig");
const privilege = @import("privilege.zig");
const scram = @import("scram.zig");
const stored_setting = @import("stored_setting.zig");
const Secret = scram.Secret;

// ── Names ──

const own_words = [_][]const u8{ "current_user", "current_role", "session_user" };

/// The name of a role, or one of the words for the own one. PUBLIC is `privilege.everybody`.
pub fn parseGrantee(parser: *Parser) Error![]const u8 {
    if (parser.matchWord("current_user") or parser.matchWord("current_role")) {
        return parser.user.current;
    }
    if (parser.matchWord("session_user")) return parser.user.session;
    const token = parser.peek();
    const name = try parser.expectIdentifier();
    if (std.mem.eql(u8, name, "none")) return isReserved(parser, token, name);
    return if (std.mem.eql(u8, name, "public")) privilege.everybody else name;
}

/// As `parseGrantee`, where everybody makes no sense. Nobody can have the name `public`.
pub fn parseName(parser: *Parser) Error![]const u8 {
    const name = try parseGrantee(parser);
    return if (name.len == 0) "public" else name;
}

pub fn parseNames(
    parser: *Parser,
    comptime parseOne: fn (*Parser) Error![]const u8,
) Error![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    while (true) {
        try names.append(parser.arena.allocator(), try parseOne(parser));
        if (!parser.match(.comma)) return names.items;
    }
}

fn parseNewName(parser: *Parser) Error![]const u8 {
    const token = parser.peek();
    for (own_words) |word| {
        if (!parser.checkWord(word)) continue;
        const upper = try std.ascii.allocUpperString(parser.arena.allocator(), word);
        const text = "{s} cannot be used as a role name here";
        return parser.refuse(token, "42939", text, .{upper});
    }
    const name = try parser.expectIdentifier();
    const is_reserved = std.mem.eql(u8, name, "public") or std.mem.eql(u8, name, "none") or
        std.mem.startsWith(u8, name, "pg_");
    return if (is_reserved) isReserved(parser, token, name) else name;
}

fn isReserved(parser: *Parser, token: Token, name: []const u8) Error {
    return parser.refuse(token, "42939", "role name \"{s}\" is reserved", .{name});
}

/// DROP ROLE takes no other word than a name.
fn parseDroppedName(parser: *Parser) Error![]const u8 {
    const token = parser.peek();
    const is_special = for (own_words) |word| {
        if (parser.checkWord(word)) break true;
    } else parser.checkWord("public");
    if (!is_special) return parser.expectIdentifier();
    return parser.refuse(token, "22023", "cannot use special role specifier in DROP ROLE", .{});
}

// ── The statements ──

/// A user is a role that can log in, and a group is another word for a role.
pub const Word = enum { role, user, group };

pub fn matchKind(parser: *Parser) ?Word {
    return for (std.enums.values(Word)) |word| {
        if (parser.matchWord(@tagName(word))) break word;
    } else null;
}

pub fn parseCreate(parser: *Parser, word: Word, or_replace: bool) Error!ast.CreateRoleStmt {
    const name = try parseNewName(parser);
    _ = parser.match(.kw_with);
    var options = try parseOptions(parser, true);
    if (word == .user and options.login == null) options.login = true;
    return .{ .name = name, .options = options, .or_replace = or_replace };
}

pub fn parseDrop(parser: *Parser) Error!ast.DropRoleStmt {
    const if_exists = try parser.matchIfExists();
    return .{ .if_exists = if_exists, .names = try parseNames(parser, parseDroppedName) };
}

pub fn parseAlter(parser: *Parser) Error!ast.Stmt {
    const is_all = parser.match(.kw_all);
    const name = if (is_all) "" else try parseName(parser);
    if (try stored_setting.parse(parser, if (is_all) null else name)) |stmt| return stmt;
    if (parser.match(.kw_rename)) {
        _ = try parser.expect(.kw_to);
        return .{ .alter_role = .{ .name = name, .new_name = try parseNewName(parser) } };
    }
    const is_grant = parser.matchWords(&.{ "add", "user" });
    if (is_grant or parser.matchWords(&.{ "drop", "user" })) return .{ .grant_role = .{
        .is_grant = is_grant,
        .roles = try parser.arena.allocator().dupe([]const u8, &.{name}),
        .members = try parseNames(parser, parseName),
        .is_alter = true,
    } };
    _ = parser.match(.kw_with);
    return .{ .alter_role = .{ .name = name, .options = try parseOptions(parser, false) } };
}

const Options = ast.RoleOptions;

/// Up to the end of the statement.
fn parseOptions(parser: *Parser, is_new: bool) Error!Options {
    var options: Options = .{};
    while (!parser.check(.eof) and !parser.check(.semicolon)) {
        const token = parser.peek();
        if (try parseFlag(parser, &options)) continue;
        if (try parseWithValue(parser, &options)) continue;
        if (is_new and try parseMembers(parser, &options)) continue;
        if (token.type != .identifier) {
            return parser.refuse(token, "42601", "expected an option of a role", .{});
        }
        const word = parser.lexeme(token);
        return parser.refuse(token, "42601", "unrecognized role option \"{s}\"", .{word});
    }
    return options;
}

fn parseFlag(parser: *Parser, options: *Options) Error!bool {
    const token = parser.peek();
    const flags = .{
        "login",       "superuser", "createdb", "createrole", "inherit",
        "replication", "bypassrls",
    };
    inline for (flags) |flag| {
        const is_on = parser.matchWord(flag);
        if (is_on or parser.matchWord("no" ++ flag)) {
            try setOnce(parser, token, &@field(options, flag), is_on);
            return true;
        }
    }
    return false;
}

fn parseWithValue(parser: *Parser, options: *Options) Error!bool {
    const token = parser.peek();
    if (parser.checkWord("unencrypted")) {
        return parser.refuse(token, "0A000", "UNENCRYPTED PASSWORD is no longer supported", .{});
    }
    const is_encrypted = parser.matchWord("encrypted");
    if (is_encrypted or parser.checkWord("password")) {
        try parser.expectWord("password");
        if (options.has_no_password or options.password != null) return isRepeated(parser, token);
        options.has_no_password = !is_encrypted and parser.match(.kw_null);
        if (!options.has_no_password) options.password = try parseText(parser);
        return true;
    }
    if (parser.matchWords(&.{ "connection", "limit" })) {
        const is_negative = parser.match(.minus);
        const digits = parser.lexeme(try parser.expect(.integer_literal));
        const count = std.fmt.parseInt(i32, digits, 10) catch {
            return parser.refuse(token, "22003", "value \"{s}\" is out of range", .{digits});
        };
        const limit = if (is_negative) -count else count;
        if (limit < -1) {
            return parser.refuse(token, "22023", "invalid connection limit: {d}", .{limit});
        }
        try setOnce(parser, token, &options.connection_limit, limit);
        return true;
    }
    if (parser.matchWords(&.{ "valid", "until" })) {
        try setOnce(parser, token, &options.valid_until, try parseText(parser));
        return true;
    }
    return false;
}

fn parseText(parser: *Parser) Error![]const u8 {
    return parser.stringText(try parser.expect(.string_literal));
}

fn parseMembers(parser: *Parser, options: *Options) Error!bool {
    const token = parser.peek();
    if (parser.matchWord("sysid")) {
        _ = try parser.expect(.integer_literal);
        return true;
    }
    const names_groups = parser.matchWords(&.{ "in", "role" }) or
        parser.matchWords(&.{ "in", "group" });
    const list = if (names_groups)
        &options.in_roles
    else if (parser.matchWord("role") or parser.matchWord("user"))
        &options.members
    else if (parser.matchWord("admin"))
        &options.admins
    else
        return false;
    try setOnce(parser, token, list, try parseNames(parser, parseName));
    return true;
}

/// `option` is null until the statement names it.
fn setOnce(parser: *Parser, token: Token, option: anytype, value: anytype) Error!void {
    if (option.* != null) return isRepeated(parser, token);
    option.* = value;
}

fn isRepeated(parser: *Parser, token: Token) Error {
    return parser.refuse(token, "42601", "conflicting or redundant options", .{});
}

// ── What they do ──

pub fn exists(db: *Database, name: []const u8) EngineError!bool {
    if (std.mem.eql(u8, name, privilege.own_name)) return true;
    if (predefined_role.find(name) != null) return true;
    return db.catalog.roleExists(name) catch |err| return Database.catalogError(err);
}

pub fn checkThere(db: *Database, name: []const u8) EngineError!void {
    if (!try exists(db, name)) return db.noObject("42704", "role", name);
}

fn checkFree(db: *Database, name: []const u8) EngineError!void {
    if (try exists(db, name)) return db.objectExists("42710", "role", name);
}

pub fn create(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.CreateRoleStmt,
) EngineError!void {
    if (!stmt.or_replace or std.mem.eql(u8, stmt.name, privilege.own_name)) {
        try checkFree(db, stmt.name);
    }
    var known = stmt.*;
    known.options = try stored(db, arena, &stmt.options);
    db.catalog.createRole(known) catch |err| return Database.catalogError(err);
    const own: []const []const u8 = &.{stmt.name};
    if (stmt.options.in_roles) |roles| {
        try change(db, arena, &.{ .is_grant = true, .roles = roles, .members = own });
    }
    if (stmt.options.members) |members| {
        try change(db, arena, &.{ .is_grant = true, .roles = own, .members = members });
    }
    if (stmt.options.admins) |members| {
        const wanted: ast.GrantRoleStmt =
            .{ .is_grant = true, .roles = own, .members = members, .admin = true };
        try change(db, arena, &wanted);
    }
    // Without the ADMIN OPTION, the one who has made the role could not change it.
    const user = db.catalog.user.current;
    if (try access.Asker.ofRole(db, user) == null) return;
    db.catalog.grantRole(stmt.name, user, true) catch |err| return Database.catalogError(err);
}

/// The options as the file has them.
fn stored(db: *Database, arena: Allocator, options: *const Options) EngineError!Options {
    var result = options.*;
    if (options.password) |password| {
        result.password = try secretText(db, arena, password);
        result.has_no_password = result.password == null;
    }
    if (options.valid_until) |until| {
        result.valid_until = if (std.ascii.eqlIgnoreCase(until, "infinity"))
            until
        else
            cast.momentText(arena, until) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                const text = "invalid input syntax for type timestamp with time zone: \"{s}\"";
                return db.refuse("22007", until, text, .{until});
            };
    }
    return result;
}

/// What the file has in the place of a password. As in PostgreSQL, the text of a secret stands for
/// itself, so a dump of `pg_authid` can set it.
fn secretText(db: *Database, arena: Allocator, password: []const u8) EngineError!?[]const u8 {
    if (password.len == 0) {
        try notice.tell(db, "empty string is not a valid password, clearing password", .{});
        return null;
    }
    if (scram.isMd5(password) or try Secret.parse(arena, password) != null) return password;
    if (scram.changedCharacter(password)) |character| {
        const text = "a password cannot have the character U+{X:0>4}";
        const err = db.refuse("0A000", "", text, .{character});
        db.detail.explain("Clients put another one in its place, and Silica would not.", .{});
        return err;
    }
    var salt: [scram.salt_size]u8 = undefined;
    db.io.random(&salt);
    const secret: Secret = .of(password, &salt, scram.default_iterations);
    return try std.fmt.allocPrint(arena, "{f}", .{secret});
}

/// What a server has to know about a role before it lets a client in.
pub const Login = struct {
    /// Null if nobody can know the password: there is none, or it is no good any more.
    secret: ?Secret,
    is_allowed: bool,
    /// Whether it has CONNECT for the database.
    can_connect: bool,
    is_superuser: bool,
    /// How many sessions it can have at once, or -1.
    connection_limit: i32,
};

/// Null if there is no such role. `arena` owns the result.
pub fn loginOf(db: *Database, arena: Allocator, name: []const u8) EngineError!?Login {
    const is_own = std.mem.eql(u8, name, privilege.own_name);
    const is_stored = db.catalog.roleExists(name) catch |err| return Database.catalogError(err);
    if (!is_stored) return if (is_own) .{
        .secret = null,
        .is_allowed = true,
        .can_connect = true,
        .is_superuser = true,
        .connection_limit = -1,
    } else null;
    const info = db.catalog.getRole(name) catch |err| return Database.catalogError(err);
    defer info.deinit();
    const password = if (try hasEnded(db, arena, &info)) "" else info.password orelse "";
    return .{
        .secret = try Secret.parse(arena, password),
        .is_allowed = info.login,
        .can_connect = try mayConnect(db, arena, name),
        .is_superuser = info.superuser,
        .connection_limit = info.connection_limit,
    };
}

fn mayConnect(db: *Database, arena: Allocator, name: []const u8) EngineError!bool {
    const asker = try access.Asker.ofRole(db, name) orelse return true;
    const place: privilege.Place = .{ .kind = .database, .name = privilege.own_name };
    return asker.has(db, arena, &place, .connect);
}

/// Whether there is a role that a server which asks for passwords would let in.
pub fn hasLogin(db: *Database, arena: Allocator) EngineError!bool {
    const roles = db.catalog.listEntries(arena, .role) catch |err|
        return Database.catalogError(err);
    return for (roles) |*entry| {
        const login = try loginOf(db, arena, entry.name) orelse continue;
        if (login.is_allowed and login.secret != null) break true;
    } else false;
}

/// Whether the moment of its VALID UNTIL is over.
fn hasEnded(
    db: *Database,
    arena: Allocator,
    info: *const Catalog.RoleInfo,
) Allocator.Error!bool {
    const text = try endOf(arena, info.valid_until orelse return false) orelse return false;
    const target: cast.Target = .{ .column_type = .timestamptz };
    const end = cast.cast(arena, .{ .text = text }, target, .explicit) catch |err|
        return if (err == error.OutOfMemory) error.OutOfMemory else false;
    return end.timestamptz <= Io.Clock.real.now(db.io).toMicroseconds();
}

/// The text of a VALID UNTIL, or null if it is no time. An earlier version kept it in its quotes.
pub fn endOf(arena: Allocator, stored_text: []const u8) Allocator.Error!?[]const u8 {
    const text = std.mem.trim(u8, stored_text, "'");
    if (std.ascii.eqlIgnoreCase(text, "infinity")) return text;
    return cast.momentText(arena, text) catch |err|
        if (err == error.OutOfMemory) error.OutOfMemory else null;
}

/// No statement changes a role that every database has.
pub fn checkMayChange(db: *Database, name: []const u8) EngineError!void {
    if (predefined_role.find(name) == null) return;
    const err = db.refuse("42939", name, "role name \"{s}\" is reserved", .{name});
    db.detail.explain("Cannot alter reserved roles.", .{});
    return err;
}

pub fn alter(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.AlterRoleStmt,
) EngineError!void {
    try checkMayChange(db, stmt.name);
    try checkThere(db, stmt.name);
    const is_own = std.mem.eql(u8, stmt.name, privilege.own_name);
    if (stmt.new_name) |new_name| {
        const is_current = std.mem.eql(u8, stmt.name, db.catalog.user.current);
        const is_of_session = is_own or std.mem.eql(u8, stmt.name, db.catalog.user.session);
        if (is_current or is_of_session) {
            const which = if (is_of_session) "session" else "current";
            return db.refuse("0A000", stmt.name, "{s} user cannot be renamed", .{which});
        }
        return rename(db, arena, stmt.name, new_name);
    }
    if (is_own) try prepareOwn(db, arena, &stmt.options);
    const options = try stored(db, arena, &stmt.options);
    db.catalog.alterRole(stmt.name, options) catch |err| return Database.catalogError(err);
}

/// The own user is in no file until it gets a password, and it can have nothing else.
fn prepareOwn(db: *Database, arena: Allocator, options: *const Options) EngineError!void {
    var others = options.*;
    others.password = null;
    others.has_no_password = false;
    // `pg_dumpall` writes all that it has.
    inline for (.{
        "login",   "superuser",   "createdb",  "createrole",
        "inherit", "replication", "bypassrls",
    }) |name| {
        if (@field(others, name) == true) @field(others, name) = null;
    }
    if (others.connection_limit == -1) others.connection_limit = null;
    if (!std.meta.eql(others, .{})) {
        const text = "of the user that every session has, only the password can change";
        return db.refuse("0A000", privilege.own_name, text, .{});
    }
    const is_stored = db.catalog.roleExists(privilege.own_name) catch |err|
        return Database.catalogError(err);
    if (is_stored) return;
    db.catalog.putRole(&.{
        .name = privilege.own_name,
        .login = true,
        .superuser = true,
        .createdb = true,
        .createrole = true,
        .replication = true,
        .bypassrls = true,
        .allocator = arena,
    }) catch |err| return Database.catalogError(err);
}

fn rename(
    db: *Database,
    arena: Allocator,
    old_name: []const u8,
    new_name: []const u8,
) EngineError!void {
    try checkFree(db, new_name);
    var info = db.catalog.getRole(old_name) catch |err| return Database.catalogError(err);
    defer info.deinit();
    var renamed = info;
    renamed.name = new_name;
    db.catalog.putRole(&renamed) catch |err| return Database.catalogError(err);
    for (try memberships(db, arena)) |*membership| {
        if (!membership.names(old_name)) continue;
        db.catalog.revokeRole(membership.role, membership.member) catch |err|
            return Database.catalogError(err);
        const role = if (std.mem.eql(u8, membership.role, old_name)) new_name else membership.role;
        const member =
            if (std.mem.eql(u8, membership.member, old_name)) new_name else membership.member;
        db.catalog.grantRole(role, member, membership.is_admin) catch |err|
            return Database.catalogError(err);
    }
    try grant.renameRole(db, arena, old_name, new_name);
    try default_privilege.renameRole(db, arena, old_name, new_name);
    try policy.renameRole(db, arena, old_name, new_name);
    try stored_setting.moveRole(db, arena, old_name, new_name);
    db.catalog.dropRole(old_name, false) catch |err| return Database.catalogError(err);
}

pub fn drop(db: *Database, arena: Allocator, stmt: *const ast.DropRoleStmt) EngineError!void {
    for (stmt.names) |name| {
        const is_current = std.mem.eql(u8, name, privilege.own_name) or
            std.mem.eql(u8, name, db.catalog.user.current);
        if (is_current or std.mem.eql(u8, name, db.catalog.user.session)) {
            const which = if (is_current) "current" else "session";
            return db.refuse("55006", name, "{s} user cannot be dropped", .{which});
        }
        if (!try exists(db, name)) {
            if (!stmt.if_exists) return db.noObject("42704", "role", name);
            try notice.skip(db, "00000", "role \"{s}\" does not exist", .{name});
            continue;
        }
        if (predefined_role.find(name) != null) {
            const text = "cannot drop role {s} because it is required by the database system";
            return db.refuse("2BP01", name, text, .{name});
        }
        var uses: std.ArrayList([]const u8) = .empty;
        try grant.addUsesOf(db, arena, name, &uses);
        try default_privilege.addUsesOf(db, arena, name, &uses);
        try policy.addUsesOf(db, arena, name, &uses);
        if (uses.items.len > 0) {
            const text = "role \"{s}\" cannot be dropped because some objects depend on it";
            const err = db.refuse("2BP01", name, text, .{name});
            db.detail.explain("{s}", .{try std.mem.join(arena, "\n", uses.items)});
            return err;
        }
        for (try memberships(db, arena)) |*membership| if (membership.names(name)) {
            db.catalog.revokeRole(membership.role, membership.member) catch |err|
                return Database.catalogError(err);
        };
        try stored_setting.moveRole(db, arena, name, null);
        db.catalog.dropRole(name, false) catch |err| return Database.catalogError(err);
    }
}

/// REASSIGN OWNED BY gives what belongs to some roles to another one. DROP OWNED BY drops it, and
/// takes everything that GRANT has given them.
pub fn owned(db: *Database, tree: *ast.AstArena, stmt: *const ast.OwnedStmt) EngineError!void {
    const arena = tree.allocator();
    for (stmt.roles) |name| try checkThere(db, name);
    if (stmt.new_role) |name| try checkThere(db, name);
    for (stmt.roles) |name| {
        const is_always_there = std.mem.eql(u8, name, privilege.own_name) or
            predefined_role.find(name) != null;
        if (is_always_there) {
            const verb = if (stmt.new_role == null) "drop" else "reassign ownership of";
            const text = "cannot {s} objects owned by role {s} because they are required by " ++
                "the database system";
            return db.refuse("2BP01", name, text, .{ verb, name });
        }
        if (stmt.new_role) |new_owner| {
            try ownership.reassign(db, arena, name, new_owner);
            continue;
        }
        try ownership.drop(db, tree, name, stmt.cascade);
        try grant.dropRole(db, arena, name);
        try default_privilege.dropRole(db, arena, name);
        try policy.dropRole(db, arena, name);
    }
}

/// The names behind TO, of which the empty one is PUBLIC.
pub fn parsePolicyRoles(parser: *Parser) Error![]const []const u8 {
    return parseNames(parser, parseGrantee);
}

// ── The role of a session ──

/// The rest of `SET ROLE` and `SET SESSION AUTHORIZATION`, or null for another setting.
pub fn parseSetting(parser: *Parser, is_local: bool) Error!?ast.SetStmt {
    // `SET SESSION ROLE x` is the same as `SET ROLE x`.
    const start: u32 = @intFromBool(parser.wordsAhead(&.{ "session", "role" }, 0) or
        parser.wordsAhead(&.{ "session", "session" }, 0));
    const names_role = parser.wordsAhead(&.{"role"}, start) and
        !parser.checkAhead(.equals, start + 1) and !parser.checkAhead(.kw_to, start + 1);
    const names_user = parser.wordsAhead(&.{ "session", "authorization" }, start);
    if (!names_role and !names_user) return null;
    const words_count: u32 = if (names_role) 1 else 2;
    parser.pos += start + words_count;
    const is_default = names_user and parser.match(.kw_default);
    return .{
        .parameter = if (names_role) "role" else "session_authorization",
        .value = if (is_default)
            null
        else if (parser.check(.string_literal))
            try parseText(parser)
        else
            try parser.expectIdentifier(),
        .is_local = is_local,
    };
}

/// Whether the user of the session may take the role, or the one who has logged in may be another
/// user.
pub fn checkSetting(db: *Database, setting: []const u8, value: []const u8) EngineError!void {
    const is_role = std.ascii.eqlIgnoreCase(setting, "role");
    if (!is_role and !std.ascii.eqlIgnoreCase(setting, "session_authorization")) return;
    if (db.definer) |definer| {
        const name = if (is_role) "role" else "session_authorization";
        const where = if (definer.is_function) "definer function" else "restricted operation";
        const text = "cannot set parameter \"{s}\" within security-{s}";
        return access.refuse(db, name, text, .{ name, where });
    }
    if (is_role and std.mem.eql(u8, value, "none")) return;
    const user = if (is_role)
        db.catalog.user.session
    else
        db.config.find("session_authorization").?.initial;
    if (std.mem.eql(u8, value, user)) return;
    if (!try exists(db, value)) {
        return db.refuse("22023", value, "role \"{s}\" does not exist", .{value});
    }
    var arena: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena.deinit();
    const may_be_it = if (is_role)
        try isReached(db, arena.allocator(), user, value)
    else
        try access.Asker.ofRole(db, user) == null;
    if (may_be_it) return;
    const what = if (is_role) "role" else "session authorization";
    return access.refuse(db, value, "permission denied to set {s} \"{s}\"", .{ what, value });
}

// ── Who belongs to whom ──

pub const Membership = struct {
    role: []const u8,
    member: []const u8,
    /// Whether the member may take in others.
    is_admin: bool,

    fn names(self: *const Membership, name: []const u8) bool {
        return std.mem.eql(u8, self.role, name) or std.mem.eql(u8, self.member, name);
    }
};

pub fn memberships(db: *Database, arena: Allocator) EngineError![]const Membership {
    const entries = db.catalog.listEntries(arena, .role_member) catch |err|
        return Database.catalogError(err);
    const all = try arena.alloc(Membership, entries.len);
    for (all, entries) |*membership, entry| {
        const role, const member = std.mem.cutScalar(u8, entry.name, ':') orelse
            return EngineError.StorageError;
        const is_admin = entry.value.len > 0 and entry.value[0] != 0;
        membership.* = .{ .role = role, .member = member, .is_admin = is_admin };
    }
    return all;
}

/// Also those of the roles that every database has.
pub fn allMemberships(db: *Database, arena: Allocator) EngineError![]const Membership {
    var known: std.ArrayList(Membership) = .empty;
    for (&predefined_role.all) |*role| for (role.roles) |name| {
        try known.append(arena, .{ .role = name, .member = role.name, .is_admin = false });
    };
    try known.appendSlice(arena, try memberships(db, arena));
    return known.items;
}

/// Whether a role is another one, or belongs to it, directly or by others.
pub fn isIn(
    all: []const Membership,
    arena: Allocator,
    member: []const u8,
    role: []const u8,
) Allocator.Error!bool {
    return hasName(try reached(all, &.{}, arena, member), role);
}

pub fn hasName(names: []const []const u8, name: []const u8) bool {
    return for (names) |own| {
        if (std.mem.eql(u8, own, name)) break true;
    } else false;
}

/// With `.inherited`, only the roles whose privileges somebody has: one with NOINHERIT gets them
/// by SET ROLE.
pub const Reach = enum { inherited, all };

/// The role itself, and those that it belongs to.
pub fn reachedBy(
    db: *Database,
    arena: Allocator,
    member: []const u8,
    reach: Reach,
) EngineError![]const []const u8 {
    var closed: std.ArrayList([]const u8) = .empty;
    if (reach == .inherited) {
        const roles = db.catalog.listEntries(arena, .role) catch |err|
            return Database.catalogError(err);
        for (roles) |*entry| {
            const info = db.catalog.getRole(entry.name) catch |err|
                return Database.catalogError(err);
            defer info.deinit();
            if (!info.inherit) try closed.append(arena, entry.name);
        }
    }
    return reached(try allMemberships(db, arena), closed.items, arena, member);
}

/// Whether somebody can become a role with SET ROLE.
pub fn isReached(
    db: *Database,
    arena: Allocator,
    user: []const u8,
    name: []const u8,
) EngineError!bool {
    if (try access.Asker.ofRole(db, user) == null) return true;
    return hasName(try reachedBy(db, arena, user, .all), name);
}

/// `closed` has the roles from which nothing leads on.
fn reached(
    all: []const Membership,
    closed: []const []const u8,
    arena: Allocator,
    member: []const u8,
) Allocator.Error![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    try names.append(arena, member);
    var next: usize = 0;
    while (next < names.items.len) : (next += 1) {
        const name = names.items[next];
        if (hasName(closed, name)) continue;
        for (all) |*membership| {
            if (!std.mem.eql(u8, membership.member, name)) continue;
            if (!hasName(names.items, membership.role)) {
                try names.append(arena, membership.role);
            }
        }
    }
    return names.items;
}

/// GRANT and REVOKE of a role.
pub fn change(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.GrantRoleStmt,
) EngineError!void {
    if (stmt.granted_by) |name| try checkThere(db, name);
    for (stmt.members) |member| try checkThere(db, member);
    for (stmt.roles) |role| {
        try checkThere(db, role);
        for (stmt.members) |member| {
            if (stmt.is_grant)
                try give(db, arena, role, member, stmt.admin)
            else
                try take(db, arena, role, member, stmt.admin != null);
        }
    }
}

fn find(all: []const Membership, role: []const u8, member: []const u8) ?*const Membership {
    return for (all) |*known| {
        if (std.mem.eql(u8, known.role, role) and std.mem.eql(u8, known.member, member)) {
            break known;
        }
    } else null;
}

fn give(
    db: *Database,
    arena: Allocator,
    role: []const u8,
    member: []const u8,
    admin: ?bool,
) EngineError!void {
    // Nobody but the owner of the database can belong to it.
    const owner = predefined_role.database_owner;
    if (std.mem.eql(u8, role, owner)) {
        return db.refuse("XX000", role, "role \"{s}\" cannot have explicit members", .{role});
    }
    if (std.mem.eql(u8, member, owner)) {
        const text = "role \"{s}\" cannot be a member of any role";
        return db.refuse("XX000", member, text, .{member});
    }
    const all = try allMemberships(db, arena);
    if (try isIn(all, arena, role, member)) {
        const text = "role \"{s}\" is a member of role \"{s}\"";
        return db.refuse("0LP01", role, text, .{ role, member });
    }
    const known = find(all, role, member);
    if (known) |found| if (found.is_admin == (admin orelse found.is_admin)) {
        const text = "role \"{s}\" has already been granted membership in role \"{s}\" by role " ++
            "\"{s}\"";
        return notice.tell(db, text, .{ member, role, privilege.own_name });
    };
    db.catalog.grantRole(role, member, admin orelse false) catch |err|
        return Database.catalogError(err);
}

fn take(
    db: *Database,
    arena: Allocator,
    role: []const u8,
    member: []const u8,
    only_admin: bool,
) EngineError!void {
    if (find(try memberships(db, arena), role, member) == null) {
        if (find(try allMemberships(db, arena), role, member) != null) {
            const text = "role \"{s}\" belongs to role \"{s}\" in every database";
            return db.refuse("0A000", role, text, .{ member, role });
        }
        const text = "role \"{s}\" has not been granted membership in role \"{s}\" by role " ++
            "\"{s}\"";
        return notice.warn(db, "01000", text, .{ member, role, privilege.own_name });
    }
    if (only_admin) {
        db.catalog.grantRole(role, member, false) catch |err| return Database.catalogError(err);
    } else db.catalog.revokeRole(role, member) catch |err| return Database.catalogError(err);
}

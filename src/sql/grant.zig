//! GRANT and REVOKE for the objects of the database: how they are read, and what they change in
//! the lists of `privilege.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const access_object = @import("access_object.zig");
const ast = @import("ast.zig");
const GrantStmt = ast.GrantStmt;
const Target = ast.GrantTarget;
const Catalog = @import("catalog.zig").Catalog;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const enum_type = @import("enum_type.zig");
const notice = @import("notice.zig");
const Parser = @import("parser.zig").Parser;
const Error = Parser.Error;
const plpgsql = @import("plpgsql.zig");
const privilege = @import("privilege.zig");
const Kind = privilege.Kind;
const List = privilege.List;
const Place = privilege.Place;
const relation = @import("relation.zig");
const role = @import("role.zig");
const routine = @import("routine.zig");
const schema = @import("schema.zig");
const typing = @import("typing.zig");

// ── How they are read ──

pub fn parse(parser: *Parser) Error!ast.Stmt {
    const is_grant = parser.match(.kw_grant);
    if (!is_grant) _ = try parser.expect(.kw_revoke);
    const is_for_admin = !is_grant and parser.matchWords(&.{ "admin", "option", "for" });
    const is_for_option = !is_grant and parser.matchWords(&.{ "grant", "option", "for" });
    const privileges = try parsePrivileges(parser);
    if (is_for_admin or !parser.check(.kw_on)) {
        return parseRoles(parser, is_grant, privileges, is_for_admin);
    }
    _ = try parser.expect(.kw_on);
    var stmt: GrantStmt = .{
        .is_grant = is_grant,
        .privileges = privileges,
        .target = try parseTarget(parser),
        .grantees = &.{},
        .is_for_option = is_for_option,
    };
    try parseGrantees(parser, &stmt);
    stmt.granted_by = try parseGrantor(parser);
    if (!is_grant) matchBehavior(parser);
    return .{ .grant = stmt };
}

/// Nothing depends on a privilege here, because all of them come from one user.
pub fn matchBehavior(parser: *Parser) void {
    if (!parser.match(.kw_cascade)) _ = parser.match(.kw_restrict);
}

/// `ALL PRIVILEGES`, `SELECT, UPDATE (a, b)` or, for the other GRANT, the names of roles.
pub fn parsePrivileges(parser: *Parser) Error![]const GrantStmt.Privilege {
    var privileges: std.ArrayList(GrantStmt.Privilege) = .empty;
    while (true) {
        const is_all = parser.match(.kw_all);
        if (is_all) _ = parser.match(.kw_privileges);
        try privileges.append(parser.arena.allocator(), .{
            .name = if (is_all) "" else try role.parseName(parser),
            .columns = try parser.parseColumnNames(),
        });
        if (is_all or !parser.match(.comma)) return privileges.items;
    }
}

/// Behind TO or FROM. The list stands in `stmt`.
pub fn parseGrantees(parser: *Parser, stmt: *GrantStmt) Error!void {
    _ = try parser.expect(if (stmt.is_grant) .kw_to else .kw_from);
    stmt.grantees = try role.parseNames(parser, parseGrantee);
    if (stmt.is_grant and parser.matchWords(&.{ "with", "grant", "option" })) {
        stmt.is_for_option = true;
    }
}

fn parseGrantee(parser: *Parser) Error![]const u8 {
    // An old word, unless it is the name.
    const is_word = parser.checkWord("group") and Parser.isName(parser.peekAhead(1));
    if (is_word) _ = parser.advance();
    return role.parseGrantee(parser);
}

fn parseGrantor(parser: *Parser) Error!?[]const u8 {
    if (!parser.matchWords(&.{ "granted", "by" })) return null;
    return try role.parseName(parser);
}

fn parseRoles(
    parser: *Parser,
    is_grant: bool,
    privileges: []const GrantStmt.Privilege,
    is_for_admin: bool,
) Error!ast.Stmt {
    const roles = try parser.arena.allocator().alloc([]const u8, privileges.len);
    for (roles, privileges) |*name, *wanted| {
        // Only the privileges of an object can have ALL or columns.
        if (wanted.name.len == 0 or wanted.columns != null) return parser.failWith("expected ON");
        name.* = wanted.name;
    }
    _ = try parser.expect(if (is_grant) .kw_to else .kw_from);
    var stmt: ast.GrantRoleStmt = .{
        .is_grant = is_grant,
        .roles = roles,
        .members = try role.parseNames(parser, role.parseName),
        .admin = if (is_for_admin) false else null,
    };
    if (is_grant and parser.match(.kw_with)) stmt.admin = try parseAdmin(parser);
    stmt.granted_by = try parseGrantor(parser);
    if (!is_grant) matchBehavior(parser);
    return .{ .grant_role = stmt };
}

/// Behind WITH. INHERIT and SET say what the member can do as the role, which nothing does here.
fn parseAdmin(parser: *Parser) Error!?bool {
    var admin: ?bool = null;
    while (true) {
        const is_admin = parser.matchWord("admin");
        if (!is_admin and !parser.matchWord("inherit")) _ = try parser.expect(.kw_set);
        const is_on = parser.matchWord("option") or parser.match(.kw_true);
        if (!is_on) _ = try parser.expect(.kw_false);
        if (is_admin) admin = is_on;
        if (!parser.match(.comma)) return admin;
    }
}

fn parseTarget(parser: *Parser) Error!Target {
    if (parser.match(.kw_all)) return parseWholeSchema(parser);
    const kind = try parseKind(parser);
    var objects: std.ArrayList(Target.Object) = .empty;
    while (true) {
        try objects.append(parser.arena.allocator(), try parseObject(parser, kind));
        if (!parser.match(.comma)) break;
    }
    return .{ .kind = kind, .objects = objects.items };
}

/// The words that can come behind ON. Without one, it is a table that has this name.
fn parseKind(parser: *Parser) Error!Target.Kind {
    const token = parser.peek();
    const next = parser.peekAhead(1);
    // Such a word is the name of a table if nothing else comes.
    if (!Parser.isName(next) or next.type == .kw_to or next.type == .kw_from) return .table;
    for (std.enums.values(Target.Kind)) |kind| {
        if (parser.matchWord(@tagName(kind))) return kind;
    }
    if (parser.checkWord("parameter") or parser.checkWord("large")) {
        const word = parser.lexeme(token);
        return parser.refuse(token, "0A000", "privileges for a {s} are not supported", .{word});
    }
    if (parser.matchWords(&.{ "foreign", "server" }) or
        parser.matchWords(&.{ "foreign", "data", "wrapper" }))
    {
        const name = try parser.expectIdentifier();
        return parser.refuse(token, "42704", "foreign server \"{s}\" does not exist", .{name});
    }
    return .table;
}

fn parseObject(parser: *Parser, kind: Target.Kind) Error!Target.Object {
    return switch (kind) {
        .table, .sequence => .{ .name = try parser.expectRelation() },
        .type, .domain => .{ .name = try parser.expectName(.type) },
        .function, .procedure, .routine => .{
            .name = try parser.expectName(.routine),
            .parameters = try parser.parseNamedParameters(),
        },
        .database, .language, .schema, .tablespace => .{ .name = try parser.expectIdentifier() },
    };
}

/// The kinds of objects that a statement can name together.
pub fn parseManyKind(parser: *Parser) Error!Target.Kind {
    const words = .{ "tables", "sequences", "functions", "procedures", "routines" };
    const kinds = [_]Target.Kind{ .table, .sequence, .function, .procedure, .routine };
    inline for (words, kinds) |word, kind| if (parser.matchWord(word)) return kind;
    return parser.failWith("expected TABLES, SEQUENCES, FUNCTIONS, PROCEDURES or ROUTINES");
}

fn parseWholeSchema(parser: *Parser) Error!Target {
    const kind = try parseManyKind(parser);
    _ = try parser.expect(.kw_in);
    try parser.expectWord("schema");
    var schemas: std.ArrayList(Target.Object) = .empty;
    while (true) {
        const name = try parser.expectIdentifier();
        try schemas.append(parser.arena.allocator(), .{ .name = name });
        if (!parser.match(.comma)) break;
    }
    return .{ .kind = kind, .is_whole_schema = true, .objects = schemas.items };
}

// ── What they do ──

pub fn execute(db: *Database, arena: Allocator, stmt: *const GrantStmt) EngineError!void {
    if (stmt.granted_by) |name| {
        try role.checkThere(db, name);
        if (!std.mem.eql(u8, name, db.catalog.user.current)) {
            return db.refuse("0A000", name, "grantor must be current user", .{});
        }
    }
    const places = try placesOf(db, arena, &stmt.target);
    for (stmt.grantees) |name| if (name.len > 0) try role.checkThere(db, name);
    // `ON x` can be a sequence.
    const kind = stmt.target.kind;
    const more: privilege.Set = if (kind == .table) Kind.sequence.all() else .empty;
    const own = try ownPrivileges(db, stmt, kindOf(kind).all().unionWith(more));
    for (places) |*place| try changePlace(db, arena, stmt, place, own);
}

pub fn kindOf(kind: Target.Kind) Kind {
    return switch (kind) {
        .table => .table,
        .sequence => .sequence,
        .database => .database,
        .domain, .type => .type,
        .function, .procedure, .routine => .function,
        .language => .language,
        .schema => .schema,
        .tablespace => .tablespace,
    };
}

/// What a statement gives or takes of whole objects, or null for ALL. Those of columns are not
/// in there. `known` has the ones that make sense.
pub fn ownPrivileges(
    db: *Database,
    stmt: *const GrantStmt,
    known: privilege.Set,
) EngineError!?privilege.Set {
    const kind = stmt.target.kind;
    var own: privilege.Set = .empty;
    for (stmt.privileges) |*wanted| {
        if (wanted.columns != null) {
            if (kind == .table) continue;
            return db.refuse("0LP01", "", "column privileges are only valid for relations", .{});
        }
        if (wanted.name.len == 0) return null;
        const found = try named(db, wanted.name);
        if (!known.contains(found)) {
            const what = if (kind == .table) "relation" else @tagName(kind);
            const text = "invalid privilege type {s} for {s}";
            return db.refuse("0LP01", wanted.name, text, .{ found.word(), what });
        }
        own.insert(found);
    }
    return own;
}

fn named(db: *Database, name: []const u8) EngineError!privilege.Privilege {
    return privilege.Privilege.named(name) orelse
        db.refuse("42601", name, "unrecognized privilege type \"{s}\"", .{name});
}

fn placesOf(db: *Database, arena: Allocator, target: *const Target) EngineError![]const Place {
    var places: std.ArrayList(Place) = .empty;
    for (target.objects) |*object| {
        if (target.is_whole_schema) {
            try schema.checkThere(db, object.name);
            try addMembers(db, arena, target.kind, object.name, &places);
        } else try places.append(arena, try placeOf(db, arena, target.kind, object));
    }
    return places.items;
}

fn placeOf(
    db: *Database,
    arena: Allocator,
    kind: Target.Kind,
    object: *const Target.Object,
) EngineError!Place {
    const name = object.name;
    switch (kind) {
        .table, .sequence => return relationPlace(db, name, kind == .sequence),
        .type => try enum_type.checkThere(db, name, .type),
        .domain => try enum_type.checkThere(db, name, .domain),
        .function, .procedure, .routine => {
            const wanted: ast.RoutineKind = switch (kind) {
                .function => .function,
                .procedure => .procedure,
                else => .routine,
            };
            const own = try routine.named(db, arena, wanted, name, object.parameters);
            return .{ .kind = .function, .name = own.name };
        },
        .schema => try schema.checkThere(db, name),
        // A client can give any name when it connects, and there is only one database.
        .database => return .{ .kind = .database, .name = privilege.own_name },
        .language => {
            const known = [_][]const u8{ "sql", "plpgsql", "c", "internal" };
            for (known, 0..) |own, i| {
                if (!std.mem.eql(u8, name, own)) continue;
                if (i < 2) break;
                const err = db.refuse("42809", name, "language \"{s}\" is not trusted", .{name});
                db.detail.explain("GRANT and REVOKE are not allowed on untrusted languages, " ++
                    "because only superusers can use untrusted languages.", .{});
                return err;
            } else return db.noObject("42704", "language", name);
        },
        .tablespace => {
            const is_there = std.mem.eql(u8, name, "pg_default") or
                std.mem.eql(u8, name, "pg_global");
            if (!is_there) return db.noObject("42704", "tablespace", name);
        },
    }
    return .{ .kind = kindOf(kind), .name = name };
}

fn relationPlace(db: *Database, name: []const u8, is_sequence: bool) EngineError!Place {
    const kind = try relation.kindOf(db, name) orelse return relation.notFound(db, name);
    const own = schema.ownName(name);
    switch (kind) {
        .index => return db.refuse("42809", name, "\"{s}\" is an index", .{own}),
        .sequence => return .{ .kind = .sequence, .name = name },
        .@"composite type" => {
            return db.refuse("42809", name, "\"{s}\" is a composite type", .{own});
        },
        .table, .view, .@"materialized view" => {
            if (is_sequence) return db.refuse("42809", name, "\"{s}\" is not a sequence", .{own});
            return .{ .kind = .table, .name = name };
        },
    }
}

fn addMembers(
    db: *Database,
    arena: Allocator,
    kind: Target.Kind,
    name: []const u8,
    places: *std.ArrayList(Place),
) EngineError!void {
    const entry_kinds: []const Catalog.EntryKind = switch (kind) {
        .table => &.{ .table, .view },
        .sequence => &.{.sequence},
        else => &.{.function},
    };
    for (entry_kinds) |entry_kind| {
        const entries = db.catalog.listEntries(arena, entry_kind) catch |err|
            return Database.catalogError(err);
        for (entries) |entry| {
            if (!std.mem.eql(u8, schema.split(entry.name).schema, name)) continue;
            if (entry_kind == .function and !try isOfKind(db, entry.name, kind)) continue;
            try places.append(arena, .{ .kind = kindOf(kind), .name = entry.name });
        }
    }
}

fn isOfKind(db: *Database, name: []const u8, kind: Target.Kind) EngineError!bool {
    if (kind == .routine) return true;
    const function = db.catalog.getFunction(name) catch |err| return Database.catalogError(err);
    return function.is_procedure == (kind == .procedure);
}

fn changePlace(
    db: *Database,
    arena: Allocator,
    stmt: *const GrantStmt,
    place: *const Place,
    own: ?privilege.Set,
) EngineError!void {
    var wanted = own orelse place.kind.all();
    const has_more = !wanted.subsetOf(place.kind.all());
    const name = schema.ownName(place.name);
    if (has_more and place.kind == .table) {
        return db.refuse("0LP01", "", "invalid privilege type USAGE for table", .{});
    }
    if (has_more) {
        const text = "sequence \"{s}\" only supports USAGE, SELECT, and UPDATE privileges";
        try notice.warn(db, "0LP01", text, .{name});
        wanted.setIntersection(place.kind.all());
    }
    if (wanted.count() > 0) try changeList(db, arena, stmt, place, wanted);
    if (place.kind != .table) return;
    const columns = try columnNames(db, arena, place.name);
    // Those that the table has for a column go with those of the table.
    const taken = wanted.intersectWith(Kind.column.all());
    if (!stmt.is_grant and taken.count() > 0) for (columns) |column| {
        try changeColumn(db, arena, stmt, place.name, column, taken);
    };
    for (stmt.privileges) |*part| for (part.columns orelse &.{}) |column| {
        const is_there = for (columns) |known| {
            if (std.mem.eql(u8, known, column)) break true;
        } else false;
        const given = try columnPrivileges(db, part);
        if (!is_there) {
            const text = "column \"{s}\" of relation \"{s}\" does not exist";
            return db.refuse("42703", column, text, .{ column, name });
        }
        try changeColumn(db, arena, stmt, place.name, column, given);
    };
}

pub fn columnNames(
    db: *Database,
    arena: Allocator,
    name: []const u8,
) EngineError![]const []const u8 {
    if (try relation.kindOf(db, name) == .view) {
        var tree: ast.AstArena = .init(arena); // Goes with the arena.
        const columns = typing.columnsOfView(&tree, db.typeSource(), name) catch |err|
            return db.typingError(err);
        const names = try arena.alloc([]const u8, columns.len);
        for (names, columns) |*own, *column| own.* = column.name;
        return names;
    }
    const table = try db.openTable(name);
    defer table.deinit(db.allocator);
    const names = try arena.alloc([]const u8, table.columns.len);
    for (names, table.columns) |*own, *column| own.* = try arena.dupe(u8, column.name);
    return names;
}

fn columnPrivileges(db: *Database, part: *const GrantStmt.Privilege) EngineError!privilege.Set {
    if (part.name.len == 0) return Kind.column.all();
    const found = try named(db, part.name);
    if (Kind.column.all().contains(found)) return .initOne(found);
    const text = "invalid privilege type {s} for column";
    return db.refuse("0LP01", part.name, text, .{found.word()});
}

fn changeColumn(
    db: *Database,
    arena: Allocator,
    stmt: *const GrantStmt,
    table: []const u8,
    column: []const u8,
    wanted: privilege.Set,
) EngineError!void {
    const place: Place = .{ .kind = .column, .owner = table, .name = column };
    // Without a list, there is nothing to take, because the owner has the whole table.
    if (!stmt.is_grant and try listOf(db, arena, &place) == null) return;
    try changeList(db, arena, stmt, &place, wanted);
}

/// Null if the object is as it was in the beginning.
pub fn listOf(db: *Database, arena: Allocator, place: *const Place) EngineError!?List {
    return db.catalog.privilegesOf(arena, place) catch |err| return Database.catalogError(err);
}

/// The columns of a table that have a list of their own.
pub fn columnsWithLists(
    db: *Database,
    arena: Allocator,
    table: []const u8,
) EngineError![]const []const u8 {
    return db.catalog.columnsWithPrivileges(arena, table) catch |err|
        return Database.catalogError(err);
}

/// Whom an object belongs to. A column belongs to the owner of its table.
pub fn ownerOf(db: *Database, arena: Allocator, place: *const Place) EngineError![]const u8 {
    const table: Place = .{ .kind = .table, .name = place.owner };
    const list = try listOf(db, arena, if (place.kind == .column) &table else place);
    return if (list) |known| known.owner else privilege.own_name;
}

pub fn store(db: *Database, place: *const Place, list: ?*const List) EngineError!void {
    db.catalog.setPrivileges(place, list) catch |err| return Database.catalogError(err);
}

fn changeList(
    db: *Database,
    arena: Allocator,
    stmt: *const GrantStmt,
    place: *const Place,
    wanted: privilege.Set,
) EngineError!void {
    var list = try listOf(db, arena, place) orelse
        try List.initialOf(arena, place, try ownerOf(db, arena, place));
    const allowed = try access_object.mayGive(db, arena, stmt, place, &list, wanted);
    if (allowed.count() == 0) return;
    list.untouched = null;
    try changeFor(db, arena, stmt, &list, allowed);
    // As in PostgreSQL, a column has no empty list.
    const is_empty = place.kind == .column and list.items.items.len == 0;
    try store(db, place, if (is_empty) null else &list);
}

pub fn changeFor(
    db: *Database,
    arena: Allocator,
    stmt: *const GrantStmt,
    list: *List,
    wanted: privilege.Set,
) EngineError!void {
    for (stmt.grantees) |grantee| {
        if (stmt.is_grant and stmt.is_for_option and grantee.len == 0) {
            return db.refuse("0LP01", "", "grant options can only be granted to roles", .{});
        }
        if (stmt.is_grant)
            try list.give(arena, grantee, wanted, stmt.is_for_option)
        else
            list.take(grantee, wanted, stmt.is_for_option);
    }
}

// ── The roles of all lists ──

pub const Known = struct { place: Place, list: List };

/// Every object that has a list.
pub fn all(db: *Database, arena: Allocator) EngineError![]const Known {
    const entries = db.catalog.listEntries(arena, .permission) catch |err|
        return Database.catalogError(err);
    var known: std.ArrayList(Known) = .empty;
    var last_table: []const u8 = "";
    for (entries) |entry| {
        const place = Place.ofText(entry.name) orelse old: {
            // An earlier version has one for each role: `t:TABLE:ROLE`.
            const names = std.mem.cutPrefix(u8, entry.name, "t:") orelse continue;
            const table, _ = std.mem.cutScalarLast(u8, names, ':') orelse continue;
            if (std.mem.eql(u8, table, last_table)) continue;
            last_table = table;
            break :old Place{ .kind = .table, .name = table };
        };
        const list = try listOf(db, arena, &place) orelse continue;
        try known.append(arena, .{ .place = place, .list = list });
    }
    return known.items;
}

pub fn renameRole(
    db: *Database,
    arena: Allocator,
    old_name: []const u8,
    new_name: []const u8,
) EngineError!void {
    for (try all(db, arena)) |known| {
        var list = known.list;
        const is_owner = std.mem.eql(u8, list.owner, old_name);
        const item = list.find(old_name);
        if (!is_owner and item == null) continue;
        if (item) |found| found.grantee = new_name;
        if (is_owner) list.owner = new_name;
        try store(db, &known.place, &list);
    }
}

/// Takes what a role has got of others. What belongs to it stays.
pub fn dropRole(db: *Database, arena: Allocator, name: []const u8) EngineError!void {
    for (try all(db, arena)) |known| {
        var list = known.list;
        const is_owner = std.mem.eql(u8, list.owner, name);
        if (is_owner or list.find(name) == null) continue;
        list.take(name, .full, false);
        const is_empty = known.place.kind == .column and list.items.items.len == 0;
        try store(db, &known.place, if (is_empty) null else &list);
    }
}

/// A line for each object that belongs to a role or gives it a privilege.
pub fn addUsesOf(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    uses: *std.ArrayList([]const u8),
) EngineError!void {
    for (try all(db, arena)) |*known| {
        const is_owner = std.mem.eql(u8, known.list.owner, name);
        if (!is_owner and known.list.find(name) == null) continue;
        // A column goes with its table.
        if (is_owner and known.place.kind == .column) continue;
        const what = try describe(db, arena, &known.place);
        const start = if (is_owner) "owner of " else "privileges for ";
        try uses.append(arena, try std.mem.concat(arena, u8, &.{ start, what }));
    }
}

fn describeRelation(db: *Database, arena: Allocator, name: []const u8) EngineError![]const u8 {
    const kind = try relation.kindOf(db, name) orelse .table;
    return std.fmt.allocPrint(arena, "{t} {s}", .{ kind, name });
}

pub fn describe(db: *Database, arena: Allocator, place: *const Place) EngineError![]const u8 {
    const name = place.name;
    return switch (place.kind) {
        .table, .sequence => describeRelation(db, arena, name),
        .column => try std.fmt.allocPrint(arena, "column {s} of {s}", .{
            name, try describeRelation(db, arena, place.owner),
        }),
        .function => described: {
            const function = db.catalog.getFunction(place.name) catch |err|
                return Database.catalogError(err);
            const sign = try plpgsql.signOf(arena, name, function.arguments());
            // As in PostgreSQL, also for a procedure.
            break :described try std.mem.concat(arena, u8, &.{ "function ", sign });
        },
        .type, .schema, .database, .language, .tablespace => try std.mem.concat(arena, u8, &.{
            @tagName(place.kind), " ", name,
        }),
    };
}

//! ALTER DEFAULT PRIVILEGES: the privileges that a new object gets by itself.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const Target = ast.GrantTarget;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const grant = @import("grant.zig");
const Parser = @import("parser.zig").Parser;
const Error = Parser.Error;
const privilege = @import("privilege.zig");
const Kind = privilege.Kind;
const List = privilege.List;
const Place = privilege.Place;
const role = @import("role.zig");
const schema = @import("schema.zig");

// ── How it is read ──

/// Behind ALTER DEFAULT PRIVILEGES.
pub fn parse(parser: *Parser) Error!ast.DefaultPrivilegesStmt {
    var roles: ?[]const []const u8 = null;
    var schemas: ?[]const []const u8 = null;
    while (true) {
        if (roles == null and parser.match(.kw_for)) {
            if (!parser.matchWord("role")) try parser.expectWord("user");
            roles = try role.parseNames(parser, role.parseName);
        } else if (schemas == null and parser.match(.kw_in)) {
            try parser.expectWord("schema");
            schemas = try role.parseNames(parser, Parser.expectIdentifier);
        } else break;
    }
    const is_grant = parser.match(.kw_grant);
    if (!is_grant) _ = try parser.expect(.kw_revoke);
    const is_for_option = !is_grant and parser.matchWords(&.{ "grant", "option", "for" });
    var stmt: ast.GrantStmt = .{
        .is_grant = is_grant,
        .privileges = try grant.parsePrivileges(parser),
        .target = undefined,
        .grantees = &.{},
        .is_for_option = is_for_option,
    };
    _ = try parser.expect(.kw_on);
    stmt.target = .{ .kind = try parseKind(parser), .objects = &.{} };
    try grant.parseGrantees(parser, &stmt);
    if (!is_grant) grant.matchBehavior(parser);
    return .{ .roles = roles orelse &.{}, .schemas = schemas orelse &.{}, .grant = stmt };
}

fn parseKind(parser: *Parser) Error!Target.Kind {
    if (parser.matchWord("types")) return .type;
    if (parser.matchWord("schemas")) return .schema;
    if (parser.matchWord("routines")) return .function;
    if (!parser.checkWord("procedures")) {
        const kind = try grant.parseManyKind(parser);
        return kind;
    }
    return parser.failWith("expected TABLES, SEQUENCES, FUNCTIONS, ROUTINES, TYPES or SCHEMAS");
}

// ── Its entries in the catalog ──

/// Whose new objects a list is for, of what kind, and in which schema.
const Rule = struct {
    owner: []const u8,
    /// Empty for all.
    schema: []const u8,
    kind: Kind,

    /// No name has a zero byte. The lists of objects begin with one.
    const mark = 1;

    fn text(self: *const Rule, arena: Allocator) Allocator.Error![]const u8 {
        const parts = .{ mark, self.owner, self.schema, letterOf(self.kind) };
        return std.fmt.allocPrint(arena, "{c}{s}\x00{s}\x00{c}", parts);
    }

    fn ofText(entry: []const u8) ?Rule {
        if (entry.len < 2 or entry[0] != mark) return null;
        const owner, const rest = std.mem.cutScalar(u8, entry[1..], 0) orelse return null;
        const name, const letter = std.mem.cutScalar(u8, rest, 0) orelse return null;
        if (letter.len != 1) return null;
        for ([_]Kind{ .table, .sequence, .function, .type, .schema }) |kind| {
            if (letterOf(kind) != letter[0]) continue;
            return .{ .owner = owner, .schema = name, .kind = kind };
        }
        return null;
    }

    /// The list that new objects have without the rule.
    fn initial(self: *const Rule, arena: Allocator) Allocator.Error!List {
        // That of a schema is only what comes to the other one.
        if (self.schema.len > 0) return .{ .owner = self.owner };
        return .initial(arena, self.kind, self.owner);
    }

    fn describe(self: *const Rule, arena: Allocator) Allocator.Error![]const u8 {
        const what = switch (self.kind) {
            .table => "relations",
            .sequence => "sequences",
            .function => "functions",
            .type => "types",
            else => "schemas",
        };
        const begin = "default privileges on new {s} belonging to role {s}{s}{s}";
        const place = if (self.schema.len > 0) " in schema " else "";
        return std.fmt.allocPrint(arena, begin, .{ what, self.owner, place, self.schema });
    }
};

/// As in `pg_default_acl`.
pub fn letterOf(kind: Kind) u8 {
    return if (kind == .sequence) 'S' else kind.letter();
}

fn find(db: *Database, arena: Allocator, rule: *const Rule) EngineError!?List {
    const record = db.catalog.getEntry(arena, .permission, try rule.text(arena)) catch |err|
        return Database.catalogError(err);
    return List.read(arena, record orelse return null) catch |err| Database.catalogError(err);
}

/// A list that says nothing new is not kept.
fn store(db: *Database, arena: Allocator, rule: *const Rule, list: *const List) EngineError!void {
    const name = try rule.text(arena);
    const is_plain = list.isSame(&try rule.initial(arena));
    const result = if (is_plain)
        db.catalog.removeEntry(.permission, name)
    else
        db.catalog.setEntry(.permission, name, try list.write(arena));
    result catch |err| return Database.catalogError(err);
}

fn remove(db: *Database, arena: Allocator, rule: *const Rule) EngineError!void {
    db.catalog.removeEntry(.permission, try rule.text(arena)) catch |err|
        return Database.catalogError(err);
}

pub const Known = struct {
    owner: []const u8,
    schema: []const u8,
    kind: Kind,
    list: List,

    fn rule(self: *const Known) Rule {
        return .{ .owner = self.owner, .schema = self.schema, .kind = self.kind };
    }

    /// The list that new objects have without the rule.
    pub fn initial(self: *const Known, arena: Allocator) Allocator.Error!List {
        return self.rule().initial(arena);
    }
};

pub fn all(db: *Database, arena: Allocator) EngineError![]const Known {
    const entries = db.catalog.listEntries(arena, .permission) catch |err|
        return Database.catalogError(err);
    var known: std.ArrayList(Known) = .empty;
    for (entries) |entry| {
        const rule = Rule.ofText(entry.name) orelse continue;
        const list = List.read(arena, entry.value) catch |err| return Database.catalogError(err);
        try known.append(arena, .{
            .owner = rule.owner,
            .schema = rule.schema,
            .kind = rule.kind,
            .list = list,
        });
    }
    return known.items;
}

// ── What it does ──

pub fn execute(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.DefaultPrivilegesStmt,
) EngineError!void {
    const kind = grant.kindOf(stmt.grant.target.kind);
    for (stmt.grant.grantees) |name| if (name.len > 0) try role.checkThere(db, name);
    const wanted = try grant.ownPrivileges(db, &stmt.grant, kind.all()) orelse kind.all();
    if (kind == .schema and stmt.schemas.len > 0) {
        const text = "cannot use IN SCHEMA clause when using GRANT/REVOKE ON SCHEMAS";
        return db.refuse("0LP01", "", text, .{});
    }
    const own: []const []const u8 = &.{db.catalog.user.current};
    for (if (stmt.roles.len > 0) stmt.roles else own) |owner| {
        try role.checkThere(db, owner);
        const everywhere: []const []const u8 = &.{""};
        for (if (stmt.schemas.len > 0) stmt.schemas else everywhere) |name| {
            if (name.len > 0) try schema.checkThere(db, name);
            const rule: Rule = .{ .owner = owner, .schema = name, .kind = kind };
            var list = try find(db, arena, &rule) orelse try rule.initial(arena);
            try grant.changeFor(db, arena, &stmt.grant, &list, wanted);
            try store(db, arena, &rule, &list);
        }
    }
}

/// Gives a new object its owner, and what the rules say.
pub fn apply(db: *Database, place: *const Place) EngineError!void {
    var arena_state: std.heap.ArenaAllocator = .init(db.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const kind = place.kind;
    const own = db.catalog.user.current;
    const everywhere = try find(db, arena, &.{ .owner = own, .schema = "", .kind = kind });
    const in_schema = if (kind == .schema) null else try find(db, arena, &.{
        .owner = own,
        .schema = schema.split(place.name).schema,
        .kind = kind,
    });
    const is_first = std.mem.eql(u8, own, privilege.own_name);
    if (is_first and everywhere == null and in_schema == null) return;
    const initial: List = try .initialOf(arena, place, own);
    var list = everywhere orelse try List.initial(arena, kind, own);
    if (in_schema) |*more| try list.addAll(arena, more);
    if (!list.isSame(&initial)) return grant.store(db, place, &list);
    if (!is_first) try grant.store(db, place, &initial);
}

// ── What goes with a role or a schema ──

pub fn renameRole(
    db: *Database,
    arena: Allocator,
    old_name: []const u8,
    new_name: []const u8,
) EngineError!void {
    for (try all(db, arena)) |known| {
        var changed = known;
        const is_owner = std.mem.eql(u8, known.owner, old_name);
        const item = known.list.find(old_name);
        if (!is_owner and item == null) continue;
        try remove(db, arena, &known.rule());
        if (item) |found| found.grantee = new_name;
        if (is_owner) {
            changed.owner = new_name;
            changed.list.owner = new_name;
        }
        try store(db, arena, &changed.rule(), &changed.list);
    }
}

pub fn dropRole(db: *Database, arena: Allocator, name: []const u8) EngineError!void {
    for (try all(db, arena)) |known| {
        if (std.mem.eql(u8, known.owner, name)) {
            try remove(db, arena, &known.rule());
            continue;
        }
        var list = known.list;
        if (list.find(name) == null) continue;
        list.take(name, .full, false);
        try store(db, arena, &known.rule(), &list);
    }
}

pub fn addUsesOf(
    db: *Database,
    arena: Allocator,
    name: []const u8,
    uses: *std.ArrayList([]const u8),
) EngineError!void {
    for (try all(db, arena)) |*known| {
        const what = try known.rule().describe(arena);
        const kinds = [_]struct { bool, []const u8 }{
            .{ std.mem.eql(u8, known.owner, name), "owner of " },
            .{ known.list.find(name) != null, "privileges for " },
        };
        for (kinds) |kind| {
            if (kind[0]) try uses.append(arena, try std.mem.concat(arena, u8, &.{ kind[1], what }));
        }
    }
}

/// The schema has another name now, or without one, it is gone.
pub fn moveSchema(
    db: *Database,
    arena: Allocator,
    old_name: []const u8,
    new_name: ?[]const u8,
) EngineError!void {
    for (try all(db, arena)) |known| {
        if (!std.mem.eql(u8, known.schema, old_name)) continue;
        try remove(db, arena, &known.rule());
        var moved = known;
        moved.schema = new_name orelse continue;
        try store(db, arena, &moved.rule(), &moved.list);
    }
}

test "the name of a rule" {
    const testing = std.testing;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    for ([_]Rule{
        .{ .owner = "me", .schema = "", .kind = .table },
        .{ .owner = "a b", .schema = "app", .kind = .sequence },
        .{ .owner = "x", .schema = "y", .kind = .function },
    }) |rule| {
        const again = Rule.ofText(try rule.text(gpa)).?;
        try testing.expectEqualStrings(rule.owner, again.owner);
        try testing.expectEqualStrings(rule.schema, again.schema);
        try testing.expectEqual(rule.kind, again.kind);
    }
    try testing.expectEqual(null, Rule.ofText("\x00rt\x00"));
    try testing.expectEqual(null, Rule.ofText("t:users:reader"));
    const rule: Rule = .{ .owner = "me", .schema = "app", .kind = .type };
    const text = "default privileges on new types belonging to role me in schema app";
    try testing.expectEqualStrings(text, try rule.describe(gpa));
}

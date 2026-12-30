//! Who an object belongs to. The owner stands in the list of its privileges (`privilege.zig`), and
//! an object without a list belongs to the user that every database has. An index belongs to the
//! owner of its table.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ast = @import("ast.zig");
const domain_type = @import("domain_type.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const enum_type = @import("enum_type.zig");
const grant = @import("grant.zig");
const notice = @import("notice.zig");
const privilege = @import("privilege.zig");
const List = privilege.List;
const Place = privilege.Place;
const relation = @import("relation.zig");
const role = @import("role.zig");
const routine = @import("routine.zig");
const schema = @import("schema.zig");
const sequence = @import("sequence.zig");

/// ALTER ... OWNER TO.
pub fn execute(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.AlterOwnerStmt,
) EngineError!void {
    const place = try placeOf(db, arena, stmt) orelse return;
    const name = stmt.name;
    if (!try role.exists(db, stmt.owner)) {
        // A dump of PostgreSQL names somebody who does not have to be here.
        const text = "role \"{s}\" does not exist, so the owner stays the same";
        return notice.tell(db, text, .{stmt.owner});
    }
    if (place.kind == .sequence) {
        const table = try sequence.tableOf(db, arena, name);
        if (table) |linked| if (!std.mem.eql(u8, try ownerOf(db, arena, &place), stmt.owner)) {
            const own = schema.ownName(name);
            const err = db.refuse("0A000", name, "cannot change owner of sequence \"{s}\"", .{own});
            const why = "Sequence \"{s}\" is linked to table \"{s}\".";
            db.detail.explain(why, .{ own, schema.ownName(linked) });
            return err;
        };
    }
    try change(db, arena, &place, stmt.owner);
}

/// Null if there is nothing to do. An index has the owner of its table.
fn placeOf(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.AlterOwnerStmt,
) EngineError!?Place {
    const name = stmt.name;
    const wanted: relation.Kind = switch (stmt.kind) {
        .table => .table,
        .view => .view,
        .materialized_view => .@"materialized view",
        .index => .index,
        .sequence => .sequence,
        .schema => {
            try schema.checkThere(db, name);
            return .{ .kind = .schema, .name = name };
        },
        // A file has only one, and it has any name that a client connects with.
        .database => return .{ .kind = .database, .name = privilege.own_name },
        .function, .procedure, .aggregate, .routine => {
            const own = try routine.owned(db, arena, stmt) orelse return null;
            return .{ .kind = .function, .name = own };
        },
        .type, .domain => {
            const is_there = switch (stmt.kind) {
                .domain => db.catalog.domainExists(name) catch |err|
                    return Database.catalogError(err),
                else => try enum_type.exists(db, name),
            };
            if (is_there) return .{ .kind = .type, .name = name };
            const other = try relation.kindOf(db, name);
            if (other == .table or other == .view or other == .@"materialized view") {
                return db.refuse("42809", name, "{s} is a table's row type", .{name});
            }
            if (stmt.if_exists) return null;
            const err = EngineError.TableNotFound;
            return db.failAs("42704", err, name, "type \"{s}\" does not exist", .{name});
        },
    };
    const found = try relation.kindOf(db, name);
    if (found == null and stmt.if_exists) {
        try schema.tellMissing(db, "relation", name);
        return null;
    }
    // ALTER TABLE is for all of them.
    const is_any = wanted == .table and found != .@"composite type";
    try relation.checkNamed(db, name, if (is_any) found orelse .table else wanted);
    return switch (found.?) {
        .table, .view, .@"materialized view" => .{ .kind = .table, .name = name },
        .sequence => .{ .kind = .sequence, .name = name },
        .@"composite type" => .{ .kind = .type, .name = name },
        .index => {
            const own = schema.ownName(name);
            try notice.warn(db, "42809", "cannot change owner of index \"{s}\"", .{own});
            return null;
        },
    };
}

/// Gives an object that is there another owner.
pub fn change(
    db: *Database,
    arena: Allocator,
    place: *const Place,
    owner: []const u8,
) EngineError!void {
    var list = try grant.listOf(db, arena, place) orelse
        try List.initialOf(arena, place, privilege.own_name);
    if (std.mem.eql(u8, list.owner, owner)) return;
    const old_owner = list.owner;
    try list.moveTo(arena, owner);
    const says_nothing = list.untouched != null and std.mem.eql(u8, owner, privilege.own_name);
    try grant.store(db, place, if (says_nothing) null else &list);
    if (place.kind != .table) return;
    for (try grant.all(db, arena)) |known| {
        if (known.place.kind != .column) continue;
        if (!std.mem.eql(u8, known.place.owner, place.name)) continue;
        var own = known.list;
        try own.moveTo(arena, owner);
        try grant.store(db, &known.place, &own);
    }
    for (try sequence.namesOf(db, arena, place.name)) |name| {
        const linked: Place = .{ .kind = .sequence, .name = name };
        const is_same = std.mem.eql(u8, try ownerOf(db, arena, &linked), old_owner);
        if (is_same) try change(db, arena, &linked, owner);
    }
}

pub const ownerOf = grant.ownerOf;

// ── REASSIGN OWNED and DROP OWNED ──

/// What belongs to a role, without the columns.
pub fn placesOf(db: *Database, arena: Allocator, owner: []const u8) EngineError![]const Place {
    var places: std.ArrayList(Place) = .empty;
    if (std.mem.eql(u8, owner, privilege.own_name)) return places.items;
    for (try grant.all(db, arena)) |*known| {
        if (known.place.kind == .column) continue;
        if (std.mem.eql(u8, known.list.owner, owner)) try places.append(arena, known.place);
    }
    return places.items;
}

pub fn reassign(
    db: *Database,
    arena: Allocator,
    old_owner: []const u8,
    new_owner: []const u8,
) EngineError!void {
    for (try placesOf(db, arena, old_owner)) |*place| try change(db, arena, place, new_owner);
}

/// Drops what belongs to a role, one kind after the other, so that what needs an object goes
/// before it.
pub fn drop(
    db: *Database,
    tree: *ast.AstArena,
    owner: []const u8,
    cascade: bool,
) EngineError!void {
    const arena = tree.allocator();
    for (std.enums.values(Dropped)) |kind| {
        // The drop before can have taken some of these.
        const names = try namesOf(db, arena, owner, kind);
        if (names.len == 0) continue;
        const stmt: ast.DropStmt = .{ .names = names, .cascade = cascade };
        switch (kind) {
            .view => try relation.drop(db, tree, .view, &stmt),
            .materialized_view => try relation.drop(db, tree, .@"materialized view", &stmt),
            .table => try relation.drop(db, tree, .table, &stmt),
            .sequence => try sequence.drop(db, arena, &.{ .names = names, .cascade = cascade }),
            .function => for (names) |name| try routine.dropFunction(db, tree, &.{
                .kind = .routine,
                .functions = &.{.{ .name = name, .is_exact = true }},
                .if_exists = true,
                .is_cascade = cascade,
            }),
            .domain => try domain_type.drop(db, tree, &stmt),
            .type => try enum_type.drop(db, tree, &stmt, .type),
            .schema => try schema.drop(db, tree, &stmt),
        }
    }
}

const Dropped = enum {
    view,
    materialized_view,
    table,
    sequence,
    function,
    domain,
    type,
    schema,
};

fn namesOf(
    db: *Database,
    arena: Allocator,
    owner: []const u8,
    wanted: Dropped,
) EngineError![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    for (try placesOf(db, arena, owner)) |*place| {
        const name = place.name;
        const kind: Dropped = switch (place.kind) {
            .table, .sequence => switch (try relation.kindOf(db, name) orelse continue) {
                .view => .view,
                .@"materialized view" => .materialized_view,
                .sequence => .sequence,
                else => .table,
            },
            .function => .function,
            .type => if (db.catalog.domainExists(name) catch |err|
                return Database.catalogError(err)) .domain else .type,
            .schema => .schema,
            .column, .database, .language, .tablespace => continue,
        };
        if (kind == wanted) try names.append(arena, name);
    }
    return names.items;
}

test "an object gets another owner" {
    const testing = std.testing;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();
    const place: Place = .{ .kind = .table, .name = "t" };
    var list: List = try .initialOf(gpa, &place, "ann");
    try list.give(gpa, "bob", .initOne(.select), true);
    try list.moveTo(gpa, "bob");
    try testing.expectEqualStrings("bob", list.owner);
    try testing.expectEqual(1, list.items.items.len);
    const texts = try list.texts(gpa);
    try testing.expectEqualStrings("bob=ar*wdDxt/bob", texts[0]);
}

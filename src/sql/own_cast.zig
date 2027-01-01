//! CREATE CAST and DROP CAST: what makes a value of one type into one of another.
//!
//! WITH FUNCTION calls a function of a user. WITH INOUT writes the value as a text and reads that
//! as the other type, and so does WITHOUT FUNCTION, which is only for types whose values are texts.
//! `typing.zig` puts the conversion into a statement: for `value::type` always, and for a value
//! that a column gets if the cast has AS ASSIGNMENT or AS IMPLICIT. Silica has no other places
//! where a value changes its type by itself because of a cast that a user has made.
//!
//! The catalog has the types and the name of the function in one entry for each cast:
//!
//!   version: u8, context: u8, method: u8, both types as in the record of a function, and the
//!   name of the function, or an empty one

const std = @import("std");
const Allocator = std.mem.Allocator;

const access = @import("access.zig");
const ast = @import("ast.zig");
const cast = @import("cast.zig");
const Target = cast.Target;
const Catalog = @import("catalog.zig").Catalog;
const Dependents = @import("dependents.zig").Dependents;
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const executor = @import("executor.zig");
const notice = @import("notice.zig");
const overload = @import("overload.zig");
const Parser = @import("parser.zig").Parser;
const plpgsql = @import("plpgsql.zig");
const routine = @import("routine.zig");
const stored_function = @import("stored_function.zig");
const StoredFunction = stored_function.StoredFunction;
const system_types = @import("system_types.zig");
const TypeName = @import("cast_failure.zig").TypeName;
const TypeModifier = @import("catalog.zig").TypeModifier;

pub const Cast = struct {
    source: Target,
    target: Target,
    method: Method,
    context: ast.CastContext,
    /// The one in the catalog. Empty if it is no cast WITH FUNCTION.
    function: []const u8 = "",

    /// The letters of `pg_cast`.
    pub const Method = enum(u8) { function = 'f', binary = 'b', text = 'i' };

    pub fn isOfType(self: *const Cast, name: []const u8) bool {
        for ([_]Target{ self.source, self.target }) |own| {
            if (std.mem.eql(u8, nameOf(own), name)) return true;
        }
        return false;
    }

    /// `cast from mood to integer`, as DROP says it.
    pub fn format(self: *const Cast, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        const from: TypeName = .{ .target = self.source };
        const to: TypeName = .{ .target = self.target };
        try writer.print("cast from {f} to {f}", .{ from, to });
    }
};

// ── The statements ────────────────────

/// Behind `CREATE CAST`.
pub fn parseCreate(parser: *Parser) Parser.Error!ast.CastStmt {
    const pair = (try parsePair(parser, false)).?;
    const method: ast.CastStmt.Method = if (parser.matchWords(&.{ "without", "function" }))
        .binary
    else if (parser.matchWords(&.{ "with", "inout" }))
        .text
    else if (parser.matchWords(&.{ "with", "function" }))
        .{ .function = .{
            .name = try parser.expectName(.routine),
            .parameters = try parser.parseNamedParameters(),
        } }
    else
        return parser.failWith("expected WITH FUNCTION, WITHOUT FUNCTION or WITH INOUT");
    const context: ast.CastContext = if (parser.matchWords(&.{ "as", "implicit" }))
        .implicit
    else if (parser.matchWords(&.{ "as", "assignment" }))
        .assignment
    else
        .explicit;
    return .{ .create = .{ .pair = pair, .method = method, .context = context } };
}

/// Behind `DROP CAST`.
pub fn parseDrop(parser: *Parser) Parser.Error!ast.CastStmt {
    const if_exists = try parser.matchIfExists();
    const start = parser.pos;
    const pair = try parsePair(parser, if_exists);
    const missing = if (pair == null) parser.nameOf(parser.tokens[start + 1]) else "";
    return .{ .drop = .{
        .pair = pair,
        .missing_type = missing,
        .if_exists = if_exists,
        .is_cascade = parser.matchCascade(),
    } };
}

/// Both types. Null for one that is not there, if that is allowed.
pub fn parsePair(parser: *Parser, may_miss: bool) Parser.Error!?ast.CastPair {
    _ = try parser.expect(.left_paren);
    if (may_miss) {
        const start = parser.pos;
        if (try parser.parseTypeName() == null and Parser.isName(parser.peek())) {
            while (!parser.match(.right_paren)) {
                if (parser.check(.eof)) return parser.failWith("expected ')'");
                _ = parser.advance();
            }
            return null;
        }
        parser.pos = start;
    }
    const source = try parser.expectTypeName();
    _ = try parser.expect(.kw_as);
    const target = try parser.expectTypeName();
    _ = try parser.expect(.right_paren);
    return .{ .source = source, .target = target };
}

pub fn execute(
    db: *Database,
    arena: Allocator,
    stmt: *const ast.CastStmt,
) EngineError![]const u8 {
    switch (stmt.*) {
        .create => |*create| try define(db, arena, create),
        .drop => |*drop| try remove(db, arena, drop),
    }
    return if (stmt.* == .create) "CREATE CAST" else "DROP CAST";
}

fn targetOf(own: ast.TypeName) Target {
    var target: Target = .fromAst(own.data_type, own.modifier);
    target.modifier.length = 0;
    return target;
}

fn define(
    db: *Database,
    arena: Allocator,
    create: *const ast.CastStmt.Create,
) EngineError!void {
    const source, const target = .{ targetOf(create.pair.source), targetOf(create.pair.target) };
    try checkOwner(db, arena, source, target);
    const names = .{ TypeName{ .target = source }, TypeName{ .target = target } };
    const ignored = "cast will be ignored because the {s} data type is a domain";
    if (target.modifier.domain != null) try notice.warn(db, "42809", ignored, .{"target"});
    if (source.modifier.domain != null) try notice.warn(db, "42809", ignored, .{"source"});
    var own: Cast = .{
        .source = source,
        .target = target,
        .method = switch (create.method) {
            .function => .function,
            .binary => .binary,
            .text => .text,
        },
        .context = create.context,
    };
    switch (create.method) {
        .function => |*named| own.function = try functionFor(db, arena, named, source, target),
        .binary => try checkBinary(db, source, target),
        .text => {},
    }
    const from_key = try keyOf(arena, source);
    const to_key = try keyOf(arena, target);
    if (std.mem.eql(u8, from_key, to_key)) {
        const text = "source data type and target data type are the same";
        return db.refuse("42P17", "", text, .{});
    }
    const known = find(&db.catalog, arena, source, target) catch |err|
        return Database.catalogError(err);
    if (known != null or isOfSystem(source, target)) {
        const text = "cast from type {f} to type {f} already exists";
        return db.refuse("42710", "", text, names);
    }
    store(&db.catalog, arena, &own) catch |err| return Database.catalogError(err);
}

fn checkOwner(
    db: *Database,
    arena: Allocator,
    source: Target,
    target: Target,
) EngineError!void {
    const asker = try access.Asker.ofRole(db, db.catalog.user.current) orelse return;
    for ([_]Target{ source, target }) |own| {
        const name = nameOf(own);
        if (name.len == 0) continue;
        if (try asker.owns(db, arena, &.{ .kind = .type, .name = name })) return;
    }
    const names = .{ TypeName{ .target = source }, TypeName{ .target = target } };
    return access.refuse(db, "", "must be owner of type {f} or type {f}", names);
}

/// The name in the catalog of the function of a cast.
fn functionFor(
    db: *Database,
    arena: Allocator,
    wanted: *const ast.CastStmt.Function,
    source: Target,
    target: Target,
) EngineError![]const u8 {
    const function = try routine.findNamed(
        db,
        arena,
        .function,
        wanted.name,
        wanted.parameters,
    ) orelse {
        if (executor.isBuiltin(wanted.name)) {
            const text = "casts with a function of Silica are not supported yet";
            return db.refuse("0A000", wanted.name, text, .{});
        }
        _ = try routine.named(db, arena, .function, wanted.name, wanted.parameters);
        unreachable; // SAFETY: `named` fails where `findNamed` finds nothing.
    };
    const wrong = "42P17";
    if (function.aggregate != null) {
        return db.refuse(wrong, "", "cast function must be a normal function", .{});
    }
    const count = function.parameters.len;
    if (count < 1 or count > 3) {
        return db.refuse(wrong, "", "cast function must take one to three arguments", .{});
    }
    if (!isLike(source, function.parameters[0].type)) {
        const text = "argument of cast function must match or be binary-coercible from source " ++
            "data type";
        return db.refuse(wrong, "", text, .{});
    }
    if (count > 1) {
        const text = "cast functions with more than one argument are not supported yet";
        return db.refuse("0A000", "", text, .{});
    }
    const is_right = switch (function.result.kind) {
        .value => |given| isLike(given, target),
        .row => |name| target.column_type != .array and std.mem.eql(u8, name, nameOf(target)),
        .record, .nothing, .trigger => false,
    };
    if (!is_right) {
        const text = "return data type of cast function must match or be binary-coercible to " ++
            "target data type";
        return db.refuse(wrong, "", text, .{});
    }
    if (function.result.is_set) {
        return db.refuse(wrong, "", "cast function must not return a set", .{});
    }
    return function.name;
}

/// Whether a value of one type is one of the other as it is.
fn isLike(from: Target, to: Target) bool {
    if (overload.isSame(from, to)) {
        return to.modifier.domain == null or overload.haveSameDomain(from, to);
    }
    return from.column_type == .text and to.column_type == .text;
}

/// Only types whose values are the same bytes can do without a function.
fn checkBinary(db: *Database, source: Target, target: Target) EngineError!void {
    const wrong = "42P17";
    for ([_]Target{ source, target }) |own| {
        if (own.modifier.domain != null) {
            const text = "domain data types must not be marked binary-compatible";
            return db.refuse(wrong, "", text, .{});
        }
        const what = switch (own.column_type) {
            .record => "composite",
            .array => "array",
            .@"enum" => "enum",
            else => continue,
        };
        return db.refuse(wrong, "", "{s} data types are not binary-compatible", .{what});
    }
    for ([_]Target{ source, target }) |own| switch (own.column_type) {
        .text, .citext, .json, .jsonpath => {},
        else => {
            const text = "a cast WITHOUT FUNCTION between these types is not supported";
            return db.refuse("0A000", "", text, .{});
        },
    };
}

fn remove(
    db: *Database,
    arena: Allocator,
    drop: *const ast.CastStmt.Drop,
) EngineError!void {
    const pair = drop.pair orelse {
        const text = "type \"{s}\" does not exist";
        return notice.skip(db, "00000", text, .{drop.missing_type});
    };
    const source, const target = .{ targetOf(pair.source), targetOf(pair.target) };
    const found = find(&db.catalog, arena, source, target) catch |err|
        return Database.catalogError(err);
    if (found) |own| {
        try checkOwner(db, arena, source, target);
        var tree: ast.AstArena = .init(arena); // Goes with the arena.
        var others: Dependents = .{ .db = db, .arena = &tree };
        try others.addTextsWith(own);
        const name = try std.fmt.allocPrint(arena, "{f}", .{own});
        const pair_shown = name["cast ".len..];
        try others.dropOrRefuse("cast", &.{pair_shown}, drop.is_cascade);
        const entry = try entryName(arena, source, target);
        return forget(&db.catalog, entry) catch |err| return Database.catalogError(err);
    }
    const names = .{ TypeName{ .target = source }, TypeName{ .target = target } };
    const text = "cast from type {f} to type {f} does not exist";
    if (drop.if_exists) return notice.skip(db, "00000", text, names);
    return db.refuse("42704", "", text, names);
}

/// The name of the entry of a cast for COMMENT ON.
pub fn commented(
    db: *Database,
    tree: *ast.AstArena,
    stmt: *const ast.CommentStmt,
) EngineError![]const u8 {
    const arena = tree.allocator();
    const pair = &stmt.cast.?;
    const source, const target = .{ targetOf(pair.source), targetOf(pair.target) };
    if (try nameIn(db, arena, source, target)) |name| {
        try checkOwner(db, arena, source, target);
        return name;
    }
    const names = .{ TypeName{ .target = source }, TypeName{ .target = target } };
    const text = "cast from type {f} to type {f} does not exist";
    return db.refuse("42704", "", text, names);
}

/// The name of the entry of a cast. Null if there is no such cast.
fn nameIn(
    db: *Database,
    arena: Allocator,
    source: Target,
    target: Target,
) EngineError!?[]const u8 {
    const name = try entryName(arena, source, target);
    const is_there = db.catalog.hasEntry(.cast, name) catch |err|
        return Database.catalogError(err);
    return if (is_there) name else null;
}

// ── The catalog ────────────────────

const version_now = 1;

/// The name that a type has because a user or an extension has made it, or an empty one.
fn nameOf(target: Target) []const u8 {
    const name = target.modifier.typeName();
    return if (name.len > 0) name else target.nameInExtension() orelse "";
}

/// A type without its limits. A name has a quote before it, so that it is no number.
fn keyOf(arena: Allocator, target: Target) Allocator.Error![]const u8 {
    const name = nameOf(target);
    if (name.len > 0) {
        const suffix = if (target.column_type == .array) "[]" else "";
        return std.fmt.allocPrint(arena, "\"{s}{s}", .{ name, suffix });
    }
    return std.fmt.allocPrint(arena, "{d}", .{system_types.numberOf(target) orelse 0});
}

/// The name of the entry. No name of a type has a zero byte.
pub fn entryName(arena: Allocator, source: Target, target: Target) Allocator.Error![]const u8 {
    const both = .{ try keyOf(arena, source), try keyOf(arena, target) };
    return std.fmt.allocPrint(arena, "{s}\x00{s}", both);
}

/// The cast from one type to another, or null if nobody has made one.
pub fn find(catalog: *Catalog, arena: Allocator, source: Target, target: Target) !?*const Cast {
    return ofEntry(catalog, arena, try entryName(arena, source, target));
}

/// The cast that has an entry with this name.
pub fn ofEntry(catalog: *Catalog, arena: Allocator, name: []const u8) !?*const Cast {
    const record = try catalog.getEntry(arena, .cast, name) orelse return null;
    return try read(catalog, arena, record);
}

/// All of them, in the order of their entries.
pub fn all(catalog: *Catalog, arena: Allocator) ![]const *const Cast {
    var casts: std.ArrayList(*const Cast) = .empty;
    for (try catalog.listEntries(arena, .cast)) |entry| {
        try casts.append(arena, try read(catalog, arena, entry.value));
    }
    return casts.items;
}

fn read(catalog: *Catalog, arena: Allocator, record: []const u8) !*const Cast {
    if (record.len < 3 or record[0] != version_now) return error.InvalidSchemaData;
    var in: stored_function.Reader = .{ .arena = arena, .rest = record[1..] };
    const own = try arena.create(Cast);
    own.context = try in.oneOf(ast.CastContext);
    own.method = try in.oneOf(Cast.Method);
    own.source = try in.target(catalog);
    own.target = try in.target(catalog);
    own.function = try in.text(u32);
    return own;
}

fn store(catalog: *Catalog, arena: Allocator, own: *const Cast) !void {
    var out: std.Io.Writer.Allocating = .init(arena);
    const writer = &out.writer;
    try writer.writeAll(&.{ version_now, @backingInt(own.context), @backingInt(own.method) });
    try stored_function.writeType(writer, own.source);
    try stored_function.writeType(writer, own.target);
    try stored_function.writeText(writer, own.function);
    const name = try entryName(arena, own.source, own.target);
    try catalog.setEntry(.cast, name, out.written());
}

/// Takes a cast away, with its comment.
pub fn forget(catalog: *Catalog, name: []const u8) !void {
    try catalog.describe(&.{ .kind = .cast, .name = name }, "");
    try catalog.removeEntry(.cast, name);
}

/// The casts that need a type or a function.
pub fn usersOf(
    db: *Database,
    arena: Allocator,
    /// The name of a type, or the one of a function in the catalog.
    what: union(enum) { type: []const u8, function: []const u8 },
) EngineError![]const *const Cast {
    var users: std.ArrayList(*const Cast) = .empty;
    const casts = all(&db.catalog, arena) catch |err| return Database.catalogError(err);
    for (casts) |own| {
        const is_user = switch (what) {
            .type => |name| own.isOfType(name),
            .function => |name| own.method == .function and std.mem.eql(u8, own.function, name),
        };
        if (is_user) try users.append(arena, own);
    }
    return users.items;
}

/// Casts of a type that gets another name.
pub const Renaming = struct {
    db: *Database,
    arena: Allocator,
    casts: []const *const Cast,
    old_name: []const u8,

    pub fn of(db: *Database, arena: Allocator, old_name: []const u8) EngineError!Renaming {
        const casts = try usersOf(db, arena, .{ .type = old_name });
        return .{ .db = db, .arena = arena, .casts = casts, .old_name = old_name };
    }

    /// Stores them, once the type has its new name.
    pub fn finish(self: *const Renaming, renamed: *const TypeModifier) EngineError!void {
        for (self.casts) |own| self.move(own, renamed) catch |err|
            return Database.catalogError(err);
    }

    fn move(self: *const Renaming, own: *const Cast, renamed: *const TypeModifier) !void {
        const catalog = &self.db.catalog;
        const old_entry = try entryName(self.arena, own.source, own.target);
        const comment = try catalog.descriptionOf(
            self.arena,
            &.{ .kind = .cast, .name = old_entry },
        );
        try forget(catalog, old_entry);
        var changed = own.*;
        for ([_]*Target{ &changed.source, &changed.target }) |target| {
            const modifier = &target.modifier;
            if (std.mem.eql(u8, modifier.typeName(), self.old_name)) modifier.setOwn(renamed);
        }
        try store(catalog, self.arena, &changed);
        const entry = try entryName(self.arena, changed.source, changed.target);
        if (comment) |text| try catalog.describe(&.{ .kind = .cast, .name = entry }, text);
    }
};

/// Gives the casts of a function its new name.
pub fn renameFunction(
    db: *Database,
    arena: Allocator,
    old_name: []const u8,
    new_name: []const u8,
) EngineError!void {
    for (try usersOf(db, arena, .{ .function = old_name })) |own| {
        var changed = own.*;
        changed.function = new_name;
        store(&db.catalog, arena, &changed) catch |err| return Database.catalogError(err);
    }
}

/// `mood_number(mood)`, as the statement has it.
pub fn signOf(db: *Database, arena: Allocator, own: *const Cast) EngineError![]const u8 {
    const function = db.catalog.getFunction(own.function) catch |err|
        return Database.catalogError(err);
    return plpgsql.signOf(arena, overload.nameOf(function.name), function.parameters);
}

// ── Those of PostgreSQL ────────────────────

/// Whether PostgreSQL has a cast between two types of its own.
fn isOfSystem(source: Target, target: Target) bool {
    const from = system_types.numberOf(source) orelse return false;
    const to = system_types.numberOf(target) orelse return false;
    if (source.modifier.domain != null or target.modifier.domain != null) return false;
    var lines = std.mem.tokenizeScalar(u8, of_system, '\n');
    while (lines.next()) |line| {
        var numbers = std.mem.tokenizeScalar(u8, line, ' ');
        // SAFETY: the text below has only numbers.
        if (std.fmt.parseInt(u32, numbers.next().?, 10) catch unreachable != from) continue;
        while (numbers.next()) |number| {
            // SAFETY: as above.
            if (std.fmt.parseInt(u32, number, 10) catch unreachable == to) return true;
        }
    }
    return false;
}

/// The numbers of types, and behind each those that `pg_cast` of PostgreSQL 16 has a cast to. Only
/// those types that Silica has too.
const of_system =
    \\16 23 25 1042 1043
    \\18 23 25 1042 1043
    \\19 25 1042 1043
    \\20 21 23 24 26 700 701 1560 1700 2202 2205 2206 4089 4096
    \\21 20 23 24 26 700 701 1700 2202 2205 2206 4089 4096
    \\23 16 18 20 21 24 26 700 701 1560 1700 2202 2205 2206 4089 4096
    \\24 20 23 26 2202
    \\25 18 19 1042 1043 2205
    \\26 20 23 24 2202 2205 2206 4089 4096
    \\114 3802
    \\650 25 869 1042 1043
    \\700 20 21 23 701 1700
    \\701 20 21 23 700 1700
    \\869 25 650 1042 1043
    \\1042 18 19 25 1043
    \\1043 18 19 25 1042 2205
    \\1082 1114 1184
    \\1083 1186
    \\1114 1082 1083 1184
    \\1184 1082 1083 1114
    \\1186 1083
    \\1560 20 23 1562
    \\1562 1560
    \\1700 20 21 23 700 701
    \\2202 20 23 24 26
    \\2205 20 23 26
    \\2206 20 23 26
    \\3802 16 20 21 23 114 700 701 1700
    \\3904 4451
    \\3906 4532
    \\3908 4533
    \\3910 4534
    \\3912 4535
    \\3926 4536
    \\4089 20 23 26
    \\4096 20 23 26
;

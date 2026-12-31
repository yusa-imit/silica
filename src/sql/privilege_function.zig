//! `has_table_privilege` and its like, `pg_has_role` and `acldefault`: what the lists of
//! `privilege.zig` say about a role.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ObjectType = @import("catalog.zig").ObjectType;
const Database = @import("engine.zig").Database;
const executor = @import("executor.zig");
const EvalError = executor.EvalError;
const Value = executor.Value;
const predefined_role = @import("predefined_role.zig");
const privilege = @import("privilege.zig");
const Kind = privilege.Kind;
const List = privilege.List;
const Place = privilege.Place;
const Privilege = privilege.Privilege;
const role = @import("role.zig");
const schema_mod = @import("schema.zig");
const set_function = @import("set_function.zig");
const system_function = @import("system_function.zig");
const Call = system_function.Call;
const evalError = system_function.evalError;
const refuse = system_function.refuse;
const system_catalog = @import("system_catalog.zig");
const Relation = system_catalog.Relation;
const Snapshot = system_catalog.Snapshot;
const system_tables = @import("system_tables.zig");
const system_text = @import("system_text.zig");

/// What a function asks about.
pub const Question = enum {
    table,
    /// Any column of a table.
    any_column,
    column,
    sequence,
    schema,
    function,
    type,
    database,
    language,
    tablespace,

    fn kind(self: Question) Kind {
        return switch (self) {
            .any_column => .column,
            inline else => |own| @field(Kind, @tagName(own)),
        };
    }

    /// Without the role, which can come before the others.
    pub fn argumentCount(self: Question) u8 {
        return if (self == .column) 3 else 2;
    }
};

/// NULL for an object that is gone.
pub fn answer(call: *Call, question: Question) EvalError!Value {
    var values = call.arguments[0..call.count];
    const has_role = values.len > question.argumentCount();
    const asking = if (has_role) try roleOf(call, values[0]) else call.db.catalog.user.current;
    if (has_role) values = values[1..];
    const wanted = values[values.len - 1];
    if (wanted != .text) return error.TypeError;
    const place = try placeOf(call, question, values[0]) orelse return .null_value;
    var asker: Asker = .{
        .call = call,
        .role = asking,
        .reached = try reachedBy(call, asking, .inherited),
    };
    if (question != .column) {
        return .{ .boolean = try asker.hasAny(question, &place, null, wanted.text) };
    }
    const column = try columnOf(call, &place, values[1]) orelse return .null_value;
    return .{ .boolean = try asker.hasAny(question, &place, column, wanted.text) };
}

fn roleOf(call: *Call, value: Value) EvalError![]const u8 {
    switch (value) {
        .integer => |found| {
            const number = std.math.cast(u32, found) orelse 0;
            // A role that is gone may do what everybody may do.
            return system_text.roleName(call.snapshot, number) orelse privilege.everybody;
        },
        .text => |text| {
            if (std.mem.eql(u8, text, "public")) return privilege.everybody;
            _ = try numberOfRole(call.db, call.snapshot, text);
            return text;
        },
        else => return error.TypeError,
    }
}

const Named = struct {
    name: []const u8,
    kind: Kind,
    columns: []const []const u8 = &.{},
    /// Everybody can read a table of the system and use its functions and types.
    is_of_system: bool = false,
};

fn placeOf(call: *Call, question: Question, value: Value) EvalError!?Named {
    const snapshot = call.snapshot;
    switch (question) {
        .table, .any_column, .column, .sequence => {
            const number = try numberOf(call, .regclass, value);
            const relation = snapshot.relations.getPtr(number) orelse return null;
            const is_sequence = relation.kind == .sequence;
            if (question == .sequence and !is_sequence) {
                return refuse(call.db, "42809", "\"{s}\" is not a sequence", .{relation.own});
            }
            return .{
                .name = relation.name,
                .kind = if (is_sequence) .sequence else .table,
                .columns = try columnNames(call.arena, relation),
                .is_of_system = relation.kind == .system or relation.kind == .system_view,
            };
        },
        .schema => {
            const name = snapshot.schemas.get(try numberOf(call, .regnamespace, value));
            return .{ .name = name orelse return null, .kind = .schema };
        },
        .function => {
            const number = try numberOf(call, .regprocedure, value);
            const function = snapshot.functions.getPtr(number) orelse
                return .{ .name = "", .kind = .function, .is_of_system = true };
            return .{ .name = function.info.name, .kind = .function };
        },
        .type => {
            const type_ = snapshot.types.getPtr(try numberOf(call, .regtype, value)) orelse
                return .{ .name = "", .kind = .type, .is_of_system = true };
            return .{ .name = type_.name, .kind = .type };
        },
        // As for GRANT, every name means the only one that there is.
        .database => return .{ .name = privilege.own_name, .kind = .database },
        .language, .tablespace => {
            const id: system_tables.Id =
                if (question == .language) .pg_language else .pg_tablespace;
            const rows = snapshot.rowsOf(id) catch |err| return evalError(call.db, err);
            // Their first two columns are the number and the name.
            for (rows) |row| if (value.eql(row[if (value == .text) 1 else 0])) {
                return .{ .name = row[1].text, .kind = question.kind() };
            };
            if (value != .text) return null;
            const names = .{ question, value.text };
            return refuse(call.db, "42704", "{t} \"{s}\" does not exist", names);
        },
    }
}

fn numberOf(call: *Call, object: ObjectType, value: Value) EvalError!u32 {
    return switch (value) {
        .integer => |found| std.math.cast(u32, found) orelse 0,
        .text => |text| (try call.numberNamed(object, text, true)).?,
        else => error.TypeError,
    };
}

fn columnNames(arena: Allocator, relation: *const Relation) Allocator.Error![]const []const u8 {
    switch (relation.kind) {
        inline .table, .view, .system => |info| {
            const names = try arena.alloc([]const u8, info.columns.len);
            for (names, info.columns) |*name, *column| name.* = column.name;
            return names;
        },
        .system_view => |view| return view.columns,
        .index, .sequence, .composite => return &.{},
    }
}

/// The name of a column, or null for a number that no column has.
fn columnOf(call: *Call, table: *const Named, value: Value) EvalError!?[]const u8 {
    const names = table.columns;
    switch (value) {
        .integer => |number| {
            if (number < 1 or number > names.len) return null;
            return names[@intCast(number - 1)];
        },
        .text => |text| {
            for (names) |name| if (std.mem.eql(u8, name, text)) return name;
            const parts = .{ text, schema_mod.ownName(table.name) };
            const why = "column \"{s}\" of relation \"{s}\" does not exist";
            return refuse(call.db, "42703", why, parts);
        },
        else => return error.TypeError,
    }
}

/// `aclexplode`: a row for each privilege of each grantee.
pub const explode: set_function.Function = .{
    .columns = &.{ "grantor", "grantee", "privilege_type", "is_grantable" },
    .types = &.{
        .{ .column_type = .integer, .modifier = .{ .precision = @backingInt(ObjectType.oid) } },
        .{ .column_type = .integer, .modifier = .{ .precision = @backingInt(ObjectType.oid) } },
        .{ .column_type = .text },
        .{ .column_type = .boolean },
    },
    .rows = explodeList,
};

fn explodeList(
    db: *Database,
    arena: Allocator,
    arguments: []const Value,
) EvalError![]const []const Value {
    const items = switch (arguments[0]) {
        .null_value => return &.{},
        .array => |items| items,
        else => return error.TypeError,
    };
    const snapshot = Snapshot.open(db) catch |err| return evalError(db, err);
    defer snapshot.release();
    var rows: std.ArrayList([]const Value) = .empty;
    for (items) |value| {
        if (value != .text) return error.TypeError;
        var list: List = .{ .owner = "" };
        list.readText(arena, value.text) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const why = "invalid input syntax for type aclitem: \"{s}\"";
            return refuse(db, "22P02", why, .{value.text});
        };
        const grantor = try numberOfRole(db, snapshot, list.owner);
        const item = &list.items.items[0];
        const has_name = item.grantee.len > 0;
        const grantee = if (has_name) try numberOfRole(db, snapshot, item.grantee) else 0;
        for (std.enums.values(Privilege)) |own| {
            if (!item.privileges.contains(own)) continue;
            const word = if (own == .temporary) "TEMPORARY" else own.word();
            try rows.append(arena, try arena.dupe(Value, &.{
                .{ .integer = grantor },
                .{ .integer = grantee },
                .{ .text = word },
                .{ .boolean = item.options.contains(own) },
            }));
        }
    }
    return rows.items;
}

fn numberOfRole(db: *Database, snapshot: *const Snapshot, name: []const u8) EvalError!u32 {
    return system_text.roleNamed(snapshot, name) orelse
        refuse(db, "42704", "role \"{s}\" does not exist", .{name});
}

fn reachedBy(
    call: *Call,
    member: []const u8,
    reach: role.Reach,
) EvalError![]const []const u8 {
    return role.reachedBy(call.db, call.arena, member, reach) catch |err|
        return evalError(call.db, err);
}

const Asker = struct {
    call: *Call,
    role: []const u8,
    /// Those whose privileges it has.
    reached: []const []const u8,

    /// `words` can name several privileges, of which one is enough.
    fn hasAny(
        self: *Asker,
        question: Question,
        place: *const Named,
        column: ?[]const u8,
        words: []const u8,
    ) EvalError!bool {
        var is_allowed = false;
        var parts = std.mem.splitScalar(u8, words, ',');
        while (parts.next()) |part| {
            const word = std.mem.trim(u8, part, " \t\r\n");
            const ending = " with grant option";
            const is_option = std.ascii.endsWithIgnoreCase(word, ending);
            const name = if (is_option) word[0 .. word.len - ending.len] else word;
            const wanted = Privilege.named(name);
            if (wanted == null or !question.kind().all().contains(wanted.?)) {
                const why = "unrecognized privilege type: \"{s}\"";
                return refuse(self.call.db, "22023", why, .{word});
            }
            if (is_allowed) continue;
            is_allowed = try self.has(question, place, column, wanted.?, is_option);
        }
        return is_allowed;
    }

    fn has(
        self: *Asker,
        question: Question,
        place: *const Named,
        column: ?[]const u8,
        wanted: Privilege,
        is_option: bool,
    ) EvalError!bool {
        if (try self.isSuperuser()) return true;
        if (place.is_of_system) return switch (place.kind) {
            .table => wanted == .select and !is_option,
            else => !is_option,
        };
        const own: Place = .{ .kind = place.kind, .name = place.name };
        if (try self.isIn(&own, wanted, is_option)) return true;
        if (question != .column and question != .any_column) return false;
        const own_column = [_][]const u8{column orelse ""};
        for (if (column == null) place.columns else &own_column) |name| {
            const part: Place = .{ .kind = .column, .owner = place.name, .name = name };
            if (try self.isIn(&part, wanted, is_option)) return true;
        }
        return false;
    }

    fn isSuperuser(self: *const Asker) EvalError!bool {
        if (std.mem.eql(u8, self.role, privilege.own_name)) return true;
        for (self.call.snapshot.roles.values()) |*info| {
            if (std.mem.eql(u8, info.name, self.role)) return info.superuser;
        }
        return false;
    }

    /// Whether the list of an object gives it to the role, to everybody, or to a role that it
    /// belongs to.
    fn isIn(self: *Asker, place: *const Place, wanted: Privilege, is_option: bool) EvalError!bool {
        if (!is_option and predefined_role.givesAll(self.reached, place.kind, wanted)) return true;
        const arena = self.call.arena;
        const known = self.call.snapshot.privilegesOf(place) catch |err|
            return evalError(self.call.db, err);
        const list = known orelse try List.initialOf(arena, place, privilege.own_name);
        for (list.items.items) |*item| {
            const own = if (is_option) &item.options else &item.privileges;
            if (!own.contains(wanted)) continue;
            if (item.grantee.len == 0) return true;
            if (role.hasName(self.reached, item.grantee)) return true;
        }
        return false;
    }
};

/// `has_parameter_privilege`. As in PostgreSQL, it asks what somebody has given with GRANT, though
/// everybody can SET most settings. There is no such GRANT here, so only superusers have it.
pub fn maySet(call: *Call) EvalError!Value {
    const values = call.arguments[0..call.count];
    const asking = if (values.len > 2)
        try roleOf(call, values[0])
    else
        call.db.catalog.user.current;
    if (values[values.len - 1] != .text) return error.TypeError;
    var parts = std.mem.splitScalar(u8, values[values.len - 1].text, ',');
    while (parts.next()) |part| {
        const word = std.mem.trim(u8, part, " \t\r\n");
        const ending = " with grant option";
        const is_option = std.ascii.endsWithIgnoreCase(word, ending);
        const name = if (is_option) word[0 .. word.len - ending.len] else word;
        const is_known = std.ascii.eqlIgnoreCase(name, "set") or
            std.ascii.eqlIgnoreCase(name, "alter system");
        if (is_known) continue;
        return refuse(call.db, "22023", "unrecognized privilege type: \"{s}\"", .{word});
    }
    const asker: Asker = .{ .call = call, .role = asking, .reached = &.{} };
    return .{ .boolean = try asker.isSuperuser() };
}

/// `pg_has_role`: whether a role belongs to another one.
pub fn hasRole(call: *Call) EvalError!Value {
    const values = call.arguments[0..call.count];
    const has_member = values.len > 2;
    const member = if (has_member) try roleOf(call, values[0]) else call.db.catalog.user.current;
    const wanted = try roleOf(call, values[values.len - 2]);
    if (values[values.len - 1] != .text) return error.TypeError;
    const all = role.allMemberships(call.db, call.arena) catch |err| return evalError(call.db, err);
    const reached = try reachedBy(call, member, .all);
    const inherited = try reachedBy(call, member, .inherited);
    var is_allowed = false;
    var parts = std.mem.splitScalar(u8, values[values.len - 1].text, ',');
    while (parts.next()) |part| {
        const word = std.mem.trim(u8, part, " \t\r\n");
        const needs_admin = std.ascii.endsWithIgnoreCase(word, " with admin option") or
            std.ascii.endsWithIgnoreCase(word, " with grant option");
        const name = word[0 .. std.mem.findScalar(u8, word, ' ') orelse word.len];
        const is_usage = std.ascii.eqlIgnoreCase(name, "usage");
        const is_known = is_usage or
            std.ascii.eqlIgnoreCase(name, "member") or std.ascii.eqlIgnoreCase(name, "set");
        if (!is_known) {
            return refuse(call.db, "22023", "unrecognized privilege type: \"{s}\"", .{word});
        }
        const asker: Asker = .{ .call = call, .role = member, .reached = reached };
        if (try asker.isSuperuser()) {
            is_allowed = true;
        } else if (!needs_admin) {
            if (role.hasName(if (is_usage) inherited else reached, wanted)) is_allowed = true;
        } else for (all) |*membership| {
            if (!membership.is_admin or !std.mem.eql(u8, membership.role, wanted)) continue;
            if (role.hasName(reached, membership.member)) is_allowed = true;
        }
    }
    return .{ .boolean = is_allowed };
}

fn initialTexts(
    db: *Database,
    arena: Allocator,
    letter: []const u8,
    owner: []const u8,
) EvalError![]const []const u8 {
    // A setting: SET and ALTER SYSTEM, which GRANT does not know here.
    if (std.mem.eql(u8, letter, "p")) {
        const text = try std.fmt.allocPrint(arena, "{s}=sA/{s}", .{ owner, owner });
        return arena.dupe([]const u8, &.{text});
    }
    const kind = if (letter.len == 1) Kind.ofLetter(letter[0]) else null;
    const found = kind orelse
        return refuse(db, "XX000", "unrecognized object type abbreviation: {s}", .{letter});
    const list: List = try .initial(arena, found, owner);
    return list.texts(arena);
}

/// `acldefault`: the list that an object of a kind has in the beginning.
pub fn initial(call: *Call) EvalError!Value {
    const letter = call.arguments[0].text;
    const number = call.numberAt(1);
    const owner = system_text.roleName(call.snapshot, number) orelse
        try std.fmt.allocPrint(call.arena, "{d}", .{number});
    const texts = try initialTexts(call.db, call.arena, letter, owner);
    const values = try call.arena.alloc(Value, texts.len);
    for (values, texts) |*value, text| value.* = .{ .text = text };
    return .{ .array = values };
}

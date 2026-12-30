//! The statements of a dump that make the roles, and what GRANT, REVOKE and ALTER DEFAULT
//! PRIVILEGES have done.

const std = @import("std");
const Allocator = std.mem.Allocator;

const default_privilege = @import("default_privilege.zig");
const Dump = @import("dump.zig").Dump;
const extension = @import("extension.zig");
const grant = @import("grant.zig");
const privilege = @import("privilege.zig");
const Kind = privilege.Kind;
const List = privilege.List;
const Place = privilege.Place;
const Privilege = privilege.Privilege;
const Set = privilege.Set;
const relation = @import("relation.zig");
const role = @import("role.zig");
const sequence = @import("sequence.zig");
const stored_setting = @import("stored_setting.zig");
const temporary = @import("temporary.zig");

pub fn writeRole(dump: *Dump, name: []const u8) !void {
    const info = try dump.db.catalog.getRole(name);
    defer info.deinit();
    const out = dump.out;
    try out.writeAll("\n");
    const is_own = std.mem.eql(u8, name, privilege.own_name);
    if (info.password != null) {
        // People pass on a dump more easily than the file.
        dump.passwords_left_out += 1;
        const which = if (is_own) name else "the next role";
        try out.print("-- The password of {s} is not in this dump.\n", .{which});
    }
    if (is_own) return; // Every database has it.
    const end = if (info.valid_until) |text| try role.endOf(dump.arena.allocator(), text) else null;
    if (info.valid_until != null and end == null) {
        // An earlier version took any text.
        try out.writeAll("-- The next role had a VALID UNTIL that is no time.\n");
    }
    try out.writeAll("CREATE ROLE ");
    try dump.writeName(name);
    try out.writeAll(" WITH");
    const options = [_]struct { bool, []const u8 }{
        .{ info.login, "LOGIN" },
        .{ info.superuser, "SUPERUSER" },
        .{ info.createdb, "CREATEDB" },
        .{ info.createrole, "CREATEROLE" },
        .{ info.inherit, "INHERIT" },
    };
    for (options) |option| {
        try out.writeAll(if (option[0]) " " else " NO");
        try out.writeAll(option[1]);
    }
    if (info.replication) try out.writeAll(" REPLICATION");
    if (info.bypassrls) try out.writeAll(" BYPASSRLS");
    if (info.connection_limit >= 0) {
        try out.print(" CONNECTION LIMIT {d}", .{info.connection_limit});
    }
    if (end) |text| {
        try out.writeAll(" VALID UNTIL ");
        try dump.writeText(text);
    }
    try out.writeAll(";\n");
}

pub fn writeMembers(dump: *Dump) !void {
    for (try role.memberships(dump.db, dump.arena.allocator())) |*membership| {
        dump.object = membership.role;
        try dump.out.writeAll("GRANT ");
        try dump.writeName(membership.role);
        try dump.out.writeAll(" TO ");
        try dump.writeName(membership.member);
        try dump.out.writeAll(if (membership.is_admin) " WITH ADMIN OPTION;\n" else ";\n");
    }
}

/// ALTER ROLE ... SET and ALTER DATABASE ... SET
pub fn writeSettings(dump: *Dump) !void {
    for (try stored_setting.all(&dump.db.catalog, dump.arena.allocator())) |*own| {
        const place = &own.place;
        dump.object = place.role;
        for (own.settings) |text| {
            const setting = stored_setting.split(text);
            const out = dump.out;
            if (place.role.len > 0) {
                try out.writeAll("ALTER ROLE ");
                try dump.writeName(place.role);
                if (place.is_of_database) try out.writeAll(" IN DATABASE " ++ privilege.own_name);
            } else if (place.is_of_database) {
                try out.writeAll("ALTER DATABASE " ++ privilege.own_name);
            } else try out.writeAll("ALTER ROLE ALL");
            try out.writeAll(" SET ");
            try stored_setting.writeName(out, setting.name);
            try out.writeAll(" TO ");
            if (std.mem.eql(u8, setting.name, "search_path") and setting.value.len > 0) {
                try out.writeAll(setting.value); // Its names have their quotes.
            } else try dump.writeText(setting.value);
            try out.writeAll(";\n");
        }
    }
}

/// What the lists of all objects say beside what is so without a GRANT.
pub fn writeLists(dump: *Dump) !void {
    const arena = dump.arena.allocator();
    for (try grant.all(dump.db, arena)) |*known| {
        const place = &known.place;
        dump.object = place.name;
        const table = if (place.kind == .column) place.owner else place.name;
        if (temporary.isName(table) or dump.broken_views.contains(table)) continue;
        const word = try wordOf(dump, place) orelse {
            // Statements of an earlier version took any name.
            try dump.out.writeAll("-- There was a GRANT for a table that is not there: ");
            try dump.writeName(place.name);
            try dump.out.writeAll("\n");
            continue;
        };
        var own_place = place.*;
        if (std.mem.eql(u8, word, "SEQUENCE")) own_place.kind = .sequence;
        const writer: ListWriter = .{
            .dump = dump,
            .kind = own_place.kind,
            .target = .{ .object = .{ .word = word, .place = &own_place } },
        };
        const owner = known.list.owner;
        const first: privilege.List = if (dump.brought_views.contains(place.name))
            try extension.firstPrivileges(arena, owner)
        else
            try .initialOf(arena, &own_place, owner);
        try writer.write(&known.list, &first);
    }
}

/// The objects that belong to somebody else than the one who reads the dump.
pub fn writeOwners(dump: *Dump) !void {
    for (try grant.all(dump.db, dump.arena.allocator())) |*known| {
        const place = &known.place;
        const owner = known.list.owner;
        const is_own = std.mem.eql(u8, owner, privilege.own_name);
        if (is_own or place.kind == .column or temporary.isName(place.name)) continue;
        dump.object = place.name;
        if (place.kind == .table and dump.leavesOut(place.name)) continue;
        const word = try wordOf(dump, place) orelse continue;
        // The sequence of a column goes with its table.
        const is_linked = place.kind == .table and
            try sequence.tableOf(dump.db, dump.arena.allocator(), place.name) != null;
        if (is_linked) continue;
        const out = dump.out;
        try out.print("ALTER {s} ", .{word});
        switch (place.kind) {
            .function => try dump.writeFunctionName(place.name),
            .table, .sequence, .type => try dump.writeFullName(place.name),
            else => try dump.writeName(place.name),
        }
        try out.writeAll(" OWNER TO ");
        try dump.writeName(owner);
        try out.writeAll(";\n");
    }
}

/// What stands before the name of the object, or null for one that is not there.
fn wordOf(dump: *Dump, place: *const Place) !?[]const u8 {
    const own = &dump.db.catalog;
    return switch (place.kind) {
        .table, .sequence => switch (try relation.kindOf(dump.db, place.name) orelse return null) {
            .sequence => "SEQUENCE",
            else => "TABLE",
        },
        .column => "TABLE",
        .function => if ((try own.getFunction(place.name)).is_procedure)
            "PROCEDURE"
        else
            "FUNCTION",
        .type => if (try own.domainExists(place.name)) "DOMAIN" else "TYPE",
        .schema => "SCHEMA",
        .database => "DATABASE",
        .language => "LANGUAGE",
        .tablespace => "TABLESPACE",
    };
}

pub fn writeDefaults(dump: *Dump) !void {
    const arena = dump.arena.allocator();
    for (try default_privilege.all(dump.db, arena)) |*known| {
        dump.object = known.schema;
        if (temporary.isSchema(known.schema)) continue;
        const writer: ListWriter = .{
            .dump = dump,
            .kind = known.kind,
            .target = .{ .rule = known },
        };
        try writer.write(&known.list, &try known.initial(arena));
    }
}

const ListWriter = struct {
    dump: *Dump,
    kind: Kind,
    target: union(enum) {
        object: struct { word: []const u8, place: *const Place },
        rule: *const default_privilege.Known,
    },

    fn write(self: *const ListWriter, list: *const List, initial: *const List) !void {
        for (initial.items.items) |*item| {
            const left: Set = if (list.find(item.grantee)) |own| own.privileges else .empty;
            const taken = item.privileges.differenceWith(left);
            if (taken.count() > 0) try self.writeStatement("REVOKE", taken, item.grantee, false);
        }
        for (list.items.items) |*item| {
            if (item.grantee.len > 0 and !try role.exists(self.dump.db, item.grantee)) {
                // Statements of an earlier version took any name.
                try self.dump.out.writeAll("-- There was a GRANT for a role that is not there: ");
                try self.dump.writeName(item.grantee);
                try self.dump.out.writeAll("\n");
                continue;
            }
            const known: Set = if (initial.find(item.grantee)) |own| own.privileges else .empty;
            const plain = item.privileges.differenceWith(item.options).differenceWith(known);
            if (plain.count() > 0) try self.writeStatement("GRANT", plain, item.grantee, false);
            const options = item.options;
            if (options.count() > 0) try self.writeStatement("GRANT", options, item.grantee, true);
        }
    }

    fn writeStatement(
        self: *const ListWriter,
        verb: []const u8,
        privileges: Set,
        grantee: []const u8,
        with_option: bool,
    ) !void {
        const out = self.dump.out;
        if (self.target == .rule) try self.writeRule();
        try out.print("{s} ", .{verb});
        try self.writePrivileges(privileges);
        try out.writeAll(" ON ");
        switch (self.target) {
            .rule => try out.writeAll(switch (self.kind) {
                .table => "TABLES",
                .sequence => "SEQUENCES",
                .function => "FUNCTIONS",
                .type => "TYPES",
                else => "SCHEMAS",
            }),
            .object => |object| {
                try out.print("{s} ", .{object.word});
                const place = object.place;
                switch (place.kind) {
                    .column => try self.dump.writeFullName(place.owner),
                    .function => try self.dump.writeFunctionName(place.name),
                    .table, .sequence, .type => try self.dump.writeFullName(place.name),
                    else => try self.dump.writeName(place.name),
                }
            },
        }
        try out.writeAll(if (verb[0] == 'G') " TO " else " FROM ");
        if (grantee.len == 0)
            try out.writeAll("PUBLIC")
        else
            try self.dump.writeName(grantee);
        try out.writeAll(if (with_option) " WITH GRANT OPTION;\n" else ";\n");
    }

    fn writeRule(self: *const ListWriter) !void {
        const rule = self.target.rule;
        const out = self.dump.out;
        try out.writeAll("ALTER DEFAULT PRIVILEGES ");
        if (!std.mem.eql(u8, rule.owner, privilege.own_name)) {
            try out.writeAll("FOR ROLE ");
            try self.dump.writeName(rule.owner);
            try out.writeAll(" ");
        }
        if (rule.schema.len == 0) return;
        try out.writeAll("IN SCHEMA ");
        try self.dump.writeName(rule.schema);
        try out.writeAll(" ");
    }

    fn writePrivileges(self: *const ListWriter, privileges: Set) !void {
        const out = self.dump.out;
        const is_column = self.kind == .column;
        if (!is_column and privileges.eql(self.kind.all())) return out.writeAll("ALL");
        var is_first = true;
        for (std.enums.values(Privilege)) |one| {
            if (!privileges.contains(one)) continue;
            if (!is_first) try out.writeAll(", ");
            is_first = false;
            try out.writeAll(one.word());
            if (!is_column) continue;
            try out.writeAll(" (");
            try self.dump.writeName(self.target.object.place.name);
            try out.writeAll(")");
        }
    }
};

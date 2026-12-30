//! What the user of a session needs before a statement makes, changes or drops a role, or gives a
//! role to another one. As in PostgreSQL, that is CREATEROLE, and the ADMIN OPTION for a role that
//! is there.

const std = @import("std");
const Allocator = std.mem.Allocator;

const access = @import("access.zig");
const Asker = access.Asker;
const ast = @import("ast.zig");
const engine = @import("engine.zig");
const Database = engine.Database;
const EngineError = engine.EngineError;
const privilege = @import("privilege.zig");
const role = @import("role.zig");
const schema = @import("schema.zig");
const stored_setting = @import("stored_setting.zig");

pub fn check(
    db: *Database,
    arena: Allocator,
    asker: *const Asker,
    stmt: *const ast.Stmt,
) EngineError!void {
    const own: Check = .{ .db = db, .arena = arena, .asker = asker };
    switch (stmt.*) {
        .create_role => |*create| try own.mayCreate(create),
        .alter_role => |*alter| if (alter.new_name != null)
            try own.mayRename(alter.name)
        else
            try own.mayAlter(alter.name, &alter.options),
        .drop_role => |*drop| try own.mayDrop(drop.names),
        .grant_role => |*grant| for (grant.roles) |name| {
            if (grant.is_grant) try own.mayHandOn(name, .grant);
            if (!grant.is_grant) try own.mayHandOn(name, .revoke);
        },
        .owned => |*owned| try own.mayEmpty(owned),
        .default_privileges => |*defaults| try own.mayChangeDefaults(defaults),
        .stored_setting => |*setting| try own.mayStore(setting),
        else => unreachable, // SAFETY: `access_object.check` calls this for these seven.
    }
}

/// The attributes that only somebody who has them can give to others.
const Attribute = enum {
    createdb,
    replication,
    bypassrls,

    fn word(comptime self: Attribute) []const u8 {
        return switch (self) {
            .createdb => "CREATEDB",
            .replication => "REPLICATION",
            .bypassrls => "BYPASSRLS",
        };
    }
};

const Check = struct {
    db: *Database,
    arena: Allocator,
    asker: *const Asker,

    /// `permission denied to alter role`
    fn refuse(
        self: *const Check,
        comptime action: []const u8,
        comptime reason: []const u8,
        args: anytype,
    ) EngineError {
        const failed = access.refuse(self.db, "", "permission denied to " ++ action, .{});
        self.db.detail.explain(reason, args);
        return failed;
    }

    fn has(self: *const Check, attribute: Attribute) bool {
        return switch (attribute) {
            inline else => |known| @field(self.asker.attributes, @tagName(known)),
        };
    }

    /// Whether the user may take others into a role: for itself, or for one that it belongs to.
    fn isAdminOf(self: *const Check, name: []const u8) EngineError!bool {
        const user = self.db.catalog.user.current;
        if (std.mem.eql(u8, user, name)) return false;
        const reached = try role.reachedBy(self.db, self.arena, user, .all);
        for (try role.memberships(self.db, self.arena)) |*membership| {
            if (!membership.is_admin or !std.mem.eql(u8, membership.role, name)) continue;
            for (reached) |own| if (std.mem.eql(u8, own, membership.member)) return true;
        }
        return false;
    }

    fn rules(self: *const Check, name: []const u8) EngineError!bool {
        return self.asker.attributes.createrole and try self.isAdminOf(name);
    }

    fn isSuperuser(self: *const Check, name: []const u8) EngineError!bool {
        return try role.exists(self.db, name) and try Asker.ofRole(self.db, name) == null;
    }

    fn mayCreate(self: *const Check, create: *const ast.CreateRoleStmt) EngineError!void {
        const own = "Only roles with the CREATEROLE attribute may create roles.";
        if (!self.asker.attributes.createrole) return self.refuse("create role", own, .{});
        const options = &create.options;
        const reason = "Only roles with the {s} attribute may create roles with the {s} attribute.";
        if (options.superuser orelse false) {
            return self.refuse("create role", reason, .{ "SUPERUSER", "SUPERUSER" });
        }
        inline for (comptime std.enums.values(Attribute)) |attribute| {
            const is_wanted = @field(options, @tagName(attribute)) orelse false;
            const word = comptime attribute.word();
            if (is_wanted and !self.has(attribute)) {
                return self.refuse("create role", reason, .{ word, word });
            }
        }
        if (create.or_replace and try role.exists(self.db, create.name)) {
            try self.mayAlter(create.name, options);
        }
        for (options.in_roles orelse &.{}) |name| try self.mayHandOn(name, .grant);
    }

    fn mayAlter(
        self: *const Check,
        name: []const u8,
        options: *const ast.RoleOptions,
    ) EngineError!void {
        if (!try role.exists(self.db, name)) return;
        const change = "Only roles with the {s} attribute may change the {s} attribute.";
        if (try self.isSuperuser(name)) return self.refuse("alter role", "Only roles with the " ++
            "SUPERUSER attribute may alter roles with the SUPERUSER attribute.", .{});
        if (options.superuser != null) {
            return self.refuse("alter role", change, .{ "SUPERUSER", "SUPERUSER" });
        }
        if (!try self.rules(name)) return self.mayAlterOwn(name, options);
        inline for (comptime std.enums.values(Attribute)) |attribute| {
            const word = comptime attribute.word();
            if (@field(options, @tagName(attribute)) != null and !self.has(attribute)) {
                return self.refuse("alter role", change, .{ word, word });
            }
        }
    }

    /// ALTER ROLE ... SET and ALTER DATABASE ... SET
    fn mayStore(self: *const Check, stmt: *const ast.StoredSettingStmt) EngineError!void {
        const db = self.db;
        if (stmt.role) |name| {
            const is_own = std.mem.eql(u8, name, db.catalog.user.current);
            // To anybody else, it says what ALTER ROLE does.
            if (!is_own) try self.mayAlter(name, &.{ .inherit = true });
        } else if (stmt.database == null) return self.refuse("alter setting", "Only roles with " ++
            "the SUPERUSER attribute may alter settings globally.", .{});
        if (stmt.role == null) {
            const place: privilege.Place = .{ .kind = .database, .name = privilege.own_name };
            const owns_it = try self.asker.owns(db, self.arena, &place);
            if (!owns_it) return access.notOwner(db, "database", place.name);
        }
        if (stmt.change != .set) return;
        const name = stmt.change.set.parameter;
        if (!stored_setting.isCustom(name)) return;
        return access.refuse(db, "", "permission denied to set parameter \"{s}\"", .{name});
    }

    /// Everybody can give itself another password.
    fn mayAlterOwn(
        self: *const Check,
        name: []const u8,
        options: *const ast.RoleOptions,
    ) EngineError!void {
        var others = options.*;
        others.password = null;
        others.has_no_password = false;
        if (!std.meta.eql(others, .{})) return self.refuse("alter role", "Only roles with the " ++
            "CREATEROLE attribute and the ADMIN option on role \"{s}\" may alter this role.", .{
            name,
        });
        const is_own = std.mem.eql(u8, name, self.db.catalog.user.current);
        if (!is_own) return self.refuse("alter role", "To change another role's password, the " ++
            "current user must have the CREATEROLE attribute and the ADMIN option on the " ++
            "role.", .{});
    }

    fn mayRename(self: *const Check, name: []const u8) EngineError!void {
        const user = &self.db.catalog.user;
        const is_own = std.mem.eql(u8, name, user.session) or std.mem.eql(u8, name, user.current);
        // The statement says that this is not possible.
        if (is_own or !try role.exists(self.db, name)) return;
        if (try self.isSuperuser(name)) return self.refuse("rename role", "Only roles with the " ++
            "SUPERUSER attribute may rename roles with the SUPERUSER attribute.", .{});
        if (!try self.rules(name)) return self.refuse("rename role", "Only roles with the " ++
            "CREATEROLE attribute and the ADMIN option on role \"{s}\" may rename this role.", .{
            name,
        });
    }

    fn mayDrop(self: *const Check, names: []const []const u8) EngineError!void {
        if (!self.asker.attributes.createrole) return self.refuse("drop role", "Only roles with " ++
            "the CREATEROLE attribute and the ADMIN option on the target roles may drop " ++
            "roles.", .{});
        const user = &self.db.catalog.user;
        for (names) |name| {
            const is_own = std.mem.eql(u8, name, user.session) or
                std.mem.eql(u8, name, user.current);
            // The statement says that this is not possible.
            if (is_own or !try role.exists(self.db, name)) continue;
            if (try self.isSuperuser(name)) return self.refuse("drop role", "Only roles with " ++
                "the SUPERUSER attribute may drop roles with the SUPERUSER attribute.", .{});
            if (!try self.isAdminOf(name)) return self.refuse("drop role", "Only roles with the " ++
                "CREATEROLE attribute and the ADMIN option on role \"{s}\" may drop this role.", .{
                name,
            });
        }
    }

    /// GRANT and REVOKE of a role.
    fn mayHandOn(
        self: *const Check,
        name: []const u8,
        comptime verb: enum { grant, revoke },
    ) EngineError!void {
        const db = self.db;
        if (!try role.exists(db, name)) return;
        const is_superuser = try self.isSuperuser(name);
        if (!is_superuser and try self.isAdminOf(name)) return;
        const text = "permission denied to " ++ @tagName(verb) ++ " role \"{s}\"";
        const failed = access.refuse(db, name, text, .{name});
        if (is_superuser)
            db.detail.explain("Only roles with the SUPERUSER attribute may " ++ @tagName(verb) ++
                " roles with the SUPERUSER attribute.", .{})
        else
            db.detail.explain("Only roles with the ADMIN option on role \"{s}\" may " ++
                @tagName(verb) ++ " this role.", .{name});
        return failed;
    }

    /// DROP OWNED and REASSIGN OWNED
    fn mayEmpty(self: *const Check, owned: *const ast.OwnedStmt) EngineError!void {
        const db = self.db;
        for (owned.roles) |name| {
            if (!try role.exists(db, name) or self.asker.is(name)) continue;
            if (owned.new_role == null) return self.refuse("drop objects", "Only roles with " ++
                "privileges of role \"{s}\" may drop objects owned by it.", .{name});
            return self.refuse("reassign objects", "Only roles with privileges of role " ++
                "\"{s}\" may reassign objects owned by it.", .{name});
        }
        const new_role = owned.new_role orelse return;
        const user = db.catalog.user.current;
        if (!try role.exists(db, new_role)) return;
        if (try role.isReached(db, self.arena, user, new_role)) return;
        return access.refuse(db, new_role, "must be able to SET ROLE \"{s}\"", .{new_role});
    }

    fn mayChangeDefaults(
        self: *const Check,
        defaults: *const ast.DefaultPrivilegesStmt,
    ) EngineError!void {
        const db = self.db;
        const own: []const []const u8 = &.{db.catalog.user.current};
        for (if (defaults.roles.len > 0) defaults.roles else own) |name| {
            if (!try role.exists(db, name)) continue;
            if (!self.asker.is(name)) {
                return access.refuse(db, "", "permission denied to change default privileges", .{});
            }
            const owner = try Asker.ofRole(db, name) orelse continue;
            for (defaults.schemas) |each| {
                const place: privilege.Place = .{ .kind = .schema, .name = each };
                if (!try schema.exists(db, each)) continue;
                if (!try owner.has(db, self.arena, &place, .create)) {
                    return access.denied(db, &place);
                }
            }
        }
    }
};

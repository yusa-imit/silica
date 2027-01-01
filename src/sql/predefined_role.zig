//! The roles that every database has, with the names and the numbers of PostgreSQL 16. No file has
//! them. Whoever belongs to one may do what it stands for, and some are only names here.

const std = @import("std");

const privilege = @import("privilege.zig");

pub const Role = struct {
    name: []const u8,
    /// Its row in `pg_roles`
    number: u32,
    /// Those that it belongs to
    roles: []const []const u8 = &.{},
};

/// Stands for whoever owns the database. The schema `public` belongs to it, so pg_dump finds
/// nothing about its owner that it would have to write.
pub const database_owner = "pg_database_owner";
/// SELECT for each table, view and sequence
pub const read_all_data = "pg_read_all_data";
/// INSERT, UPDATE and DELETE for each table, view and sequence
pub const write_all_data = "pg_write_all_data";
/// Sees what the other sessions do
pub const read_all_stats = "pg_read_all_stats";
/// Stops the sessions of others
pub const signal_backend = "pg_signal_backend";
/// CHECKPOINT
pub const checkpoint = "pg_checkpoint";
/// COPY from a file of the server
pub const read_files = "pg_read_server_files";
/// COPY to a file of the server
pub const write_files = "pg_write_server_files";

pub const all = [_]Role{
    .{ .name = "pg_monitor", .number = 3373, .roles = &.{
        "pg_read_all_settings", read_all_stats, "pg_stat_scan_tables",
    } },
    .{ .name = "pg_read_all_settings", .number = 3374 },
    .{ .name = read_all_stats, .number = 3375 },
    .{ .name = "pg_stat_scan_tables", .number = 3377 },
    .{ .name = signal_backend, .number = 4200 },
    .{ .name = checkpoint, .number = 4544 },
    .{ .name = "pg_use_reserved_connections", .number = 4550 },
    .{ .name = read_files, .number = 4569 },
    .{ .name = write_files, .number = 4570 },
    .{ .name = "pg_execute_server_program", .number = 4571 },
    .{ .name = database_owner, .number = 6171 },
    .{ .name = read_all_data, .number = 6181 },
    .{ .name = write_all_data, .number = 6182 },
    .{ .name = "pg_create_subscription", .number = 6304 },
};

pub fn find(name: []const u8) ?*const Role {
    if (!std.mem.startsWith(u8, name, "pg_")) return null;
    return for (&all) |*role| {
        if (std.mem.eql(u8, role.name, name)) break role;
    } else null;
}

/// Whether somebody with the privileges of `roles` has one for each object of a kind.
pub fn givesAll(
    roles: []const []const u8,
    kind: privilege.Kind,
    wanted: privilege.Privilege,
) bool {
    var reads = false;
    var writes = false;
    for (roles) |name| {
        if (std.mem.eql(u8, name, read_all_data)) reads = true;
        if (std.mem.eql(u8, name, write_all_data)) writes = true;
    }
    return switch (kind) {
        .table, .column, .sequence => switch (wanted) {
            .select => reads,
            .insert, .update, .delete => writes,
            else => false,
        },
        .schema => wanted == .usage and (reads or writes),
        else => false,
    };
}

const testing = std.testing;

test "the roles have different names and numbers" {
    for (&all, 0..) |*role, i| {
        try testing.expectEqual(role, find(role.name).?);
        for (role.roles) |name| try testing.expect(find(name) != null);
        for (all[0..i]) |*other| try testing.expect(other.number < role.number);
    }
    try testing.expectEqual(null, find("pg_nobody"));
    try testing.expectEqual(null, find("silica"));
}

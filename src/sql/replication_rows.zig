//! What the servers of a group know of each other, as PostgreSQL shows it: the views
//! `pg_stat_replication` of the one that leads and `pg_stat_wal_receiver` of the others, and the
//! functions for places in the log.
//!
//! In a group, a place is the number of a record in its log, and for a database alone that of a
//! commit.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Database = @import("engine.zig").Database;
const EvalError = @import("executor.zig").EvalError;
const Kind = @import("extended.zig").Kind;
const log_place = @import("log_place.zig");
const Network = @import("network.zig").Network;
const quorum = @import("../storage/quorum.zig");
const Rows = @import("system_rows.zig").Rows;
const set_function = @import("set_function.zig");
const system_catalog = @import("system_catalog.zig");
const system_function = @import("system_function.zig");
const Value = @import("executor.zig").Value;

/// Those that the leader hears from. One that is silent has no row, as in PostgreSQL.
pub fn addFollowers(rows: *Rows) !void {
    const group = try stateOf(rows.snapshot.db, rows.arena) orelse return;
    if (!group.leads()) return;
    for (group.servers) |*server| {
        if (server.is_this or server.is_there != true) continue;
        const place = try placeOf(rows.arena, server.log_index);
        const address = addressOf(server);
        const votes = server.membership == .voter;
        try rows.add(.pg_stat_replication, .{
            .pid = server.id,
            .usesysid = system_catalog.owner,
            .usename = "silica",
            .application_name = try std.fmt.allocPrint(rows.arena, "server {d}", .{server.id}),
            .client_addr = address,
            .client_hostname = if (address == .null_value) server.host else null,
            .client_port = server.port,
            .state = if (votes) "streaming" else "catchup",
            .sent_lsn = place,
            .write_lsn = place,
            .flush_lsn = place,
            // Each of them does it as soon as it hears that most of them have it.
            .replay_lsn = place,
            .sync_priority = @intFromBool(votes),
            .sync_state = if (votes) "quorum" else "async",
        });
    }
}

/// Of a server that another one leads.
pub fn addReceiver(rows: *Rows) !void {
    const group = try stateOf(rows.snapshot.db, rows.arena) orelse return;
    const leader = group.leader() orelse return;
    if (leader.is_this) return;
    const place = try placeOf(rows.arena, group.log_index);
    try rows.add(.pg_stat_wal_receiver, .{
        .pid = leader.id,
        .status = "streaming",
        .written_lsn = place,
        .flushed_lsn = place,
        .latest_end_lsn = place,
        .sender_host = leader.host,
        .sender_port = leader.port,
    });
}

fn addressOf(server: *const quorum.Server) Value {
    const address = Network.parseInet(server.host) catch return .null_value;
    return .{ .inet = address };
}

fn placeOf(arena: Allocator, place: ?u64) Allocator.Error!Value {
    const number = place orelse return .null_value;
    return .{ .extended = try log_place.ofNumber(arena, number) };
}

fn stateOf(db: *Database, arena: Allocator) Allocator.Error!?quorum.State {
    const group = db.pages.quorum orelse return null;
    return try group.look(arena);
}

// ── Functions ────────────────────────

/// `pg_current_wal_lsn()` and its like. All of them are the same, for a commit is on the disk when
/// anybody can see it.
pub fn current(db: *Database, arena: Allocator, _: []const Value) EvalError!Value {
    if (try stateOf(db, arena)) |group| {
        if (!group.leads()) return refuse(db, "recovery is in progress");
        return placeOf(arena, group.log_index);
    }
    var snapshot = try db.storage.store.begin_read(db.io);
    defer snapshot.end(db.io);
    return placeOf(arena, snapshot.lsn);
}

fn refuse(db: *Database, comptime message: []const u8) EvalError {
    return system_function.evalError(db, db.refuse("55000", "", message, .{}));
}

/// `pg_last_wal_receive_lsn()`: what this server has got of another one that leads.
pub fn received(db: *Database, arena: Allocator, _: []const Value) EvalError!Value {
    const group = try stateOf(db, arena) orelse return .null_value;
    return if (group.leads()) .null_value else placeOf(arena, group.log_index);
}

/// `pg_last_wal_replay_lsn()`: what a query on this server can see of that.
pub fn replayed(db: *Database, arena: Allocator, _: []const Value) EvalError!Value {
    const group = try stateOf(db, arena) orelse return .null_value;
    return if (group.leads()) .null_value else placeOf(arena, group.applied_index);
}

/// `pg_last_xact_replay_timestamp()`: when this server has made the last commit of another one its
/// own, by its own clock.
pub fn replayedAt(db: *Database, arena: Allocator, _: []const Value) EvalError!Value {
    const group = try stateOf(db, arena) orelse return .null_value;
    if (group.leads()) return .null_value;
    return if (group.applied_at) |moment| .{ .timestamptz = moment } else .null_value;
}

/// `pg_is_wal_replay_paused()`
pub fn isPaused(db: *Database, arena: Allocator, _: []const Value) EvalError!Value {
    const group = try stateOf(db, arena);
    if (group == null or group.?.leads()) return refuse(db, "recovery is not in progress");
    return .{ .boolean = false };
}

/// `mxid_age(number)`, which says how near the end of some numbers of PostgreSQL is. Silica has
/// none of them.
pub fn age(_: *Database, _: Allocator, _: []const Value) EvalError!Value {
    return .{ .integer = 0 };
}

/// `pg_ls_waldir()`: the files of the log.
pub const files_function: set_function.Function = .{
    .args_min = 0,
    .args_max = 0,
    .columns = &.{ "name", "size", "modification" },
    .types = &.{
        .{ .column_type = .text },
        .{ .column_type = .integer },
        .{ .column_type = .timestamptz },
    },
    .rows = files,
};

fn files(db: *Database, arena: Allocator, _: []const Value) EvalError![]const []const Value {
    const own = db.storage.dir orelse return &.{}; // In memory
    const database_name = std.fs.path.basename(db.storage.path);
    const name = try std.fmt.allocPrint(arena, "{s}-wal", .{database_name});
    var dir = own.openDir(db.io, name, .{ .iterate = true }) catch return &.{};
    defer dir.close(db.io);
    var rows: std.ArrayList([]const Value) = .empty;
    var entries = dir.iterate();
    while (entries.next(db.io) catch return rows.items) |entry| {
        if (entry.kind != .file) continue;
        // It can be gone by now.
        const found = dir.statFile(db.io, entry.name, .{}) catch continue;
        try rows.append(arena, try arena.dupe(Value, &.{
            .{ .text = try arena.dupe(u8, entry.name) },
            .{ .integer = std.math.lossyCast(i64, found.size) },
            .{ .timestamptz = found.mtime.toMicroseconds() },
        }));
    }
    return rows.items;
}

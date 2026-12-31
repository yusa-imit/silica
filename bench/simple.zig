//! `zig build bench`: how long single operations take, with one client in the same process.

const std = @import("std");
const Io = std.Io;

const silica = @import("silica");
const Database = silica.engine.Database;

const common = @import("common.zig");

const rows_max = 100_000;

pub fn main(init: std.process.Init) !void {
    // Each commit waits for the disk, so the first line is about the disk more than about Silica.
    std.debug.print("Inserted rows per second:\n", .{});
    std.debug.print("  Rows in one commit   Default   wal_mode = false\n", .{});
    for ([_]u32{ 1, 100, 10_000 }) |rows_per_commit| {
        const safe = try insertRate(init, rows_per_commit, .{});
        const fast = try insertRate(init, rows_per_commit, .{ .wal_mode = false });
        std.debug.print("  {d:18} {d:9} {d:18}\n", .{ rows_per_commit, safe, fast });
    }

    var own: common.TemporaryFile = try .open(init.io, init.gpa, "bench.db", .{});
    defer own.close();
    try common.run(&own.db, "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)");
    try common.run(&own.db, std.fmt.comptimePrint(
        "INSERT INTO t SELECT i, 'row' || i FROM generate_series(1, {d}) i",
        .{rows_max},
    ));
    try find(init.io, &own.db);
    try scan(init.io, &own.db);
}

/// How many rows a second a new table takes, each from a statement of its own.
fn insertRate(
    init: std.process.Init,
    rows_per_commit: u32,
    options: silica.engine.OpenOptions,
) !u64 {
    var own: common.TemporaryFile = try .open(init.io, init.gpa, "bench.db", options);
    defer own.close();
    const db = &own.db;
    try common.run(db, "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)");

    const count: u32 = if (rows_per_commit == 1) 2_000 else 20_000;
    const start = Io.Clock.awake.now(init.io);
    for (0..count) |i| {
        if (i % rows_per_commit == 0) try common.run(db, "BEGIN");
        var buffer: [64]u8 = undefined;
        const text = "INSERT INTO t VALUES ({d}, 'row{d}')";
        try common.run(db, try std.fmt.bufPrint(&buffer, text, .{ i, i }));
        if (i % rows_per_commit == rows_per_commit - 1) try common.run(db, "COMMIT");
    }
    return perSecond(init.io, start, count);
}

/// Finds rows by their keys, with a text for each and with a statement that is prepared once.
fn find(io: Io, db: *Database) !void {
    const count = 20_000;
    var start = Io.Clock.awake.now(io);
    for (0..count) |i| {
        var buffer: [64]u8 = undefined;
        const text = "SELECT name FROM t WHERE id = {d}";
        var result = try db.exec(try std.fmt.bufPrint(&buffer, text, .{keyOf(i)}));
        defer result.close(db.allocator);
        std.debug.assert(try common.countRows(&result) == 1);
    }
    std.debug.print("Find rows by key: {d} rows/s\n", .{perSecond(io, start, count)});

    var statement = try db.prepare(db.allocator, "SELECT name FROM t WHERE id = $1");
    defer statement.close();
    start = Io.Clock.awake.now(io);
    for (0..count) |i| {
        try statement.bind(0, .{ .integer = keyOf(i) });
        var result = try statement.execute();
        defer result.close(db.allocator);
        std.debug.assert(try common.countRows(&result) == 1);
    }
    const rate = perSecond(io, start, count);
    std.debug.print("Find rows by key, prepared once: {d} rows/s\n", .{rate});
}

fn scan(io: Io, db: *Database) !void {
    const start = Io.Clock.awake.now(io);
    var result = try db.exec("SELECT id, name FROM t WHERE id > 100");
    defer result.close(db.allocator);
    const count = try common.countRows(&result);
    std.debug.print("Read a table: {d} rows/s\n", .{perSecond(io, start, count)});
}

/// One of the keys, far from the one before it.
fn keyOf(i: usize) i64 {
    return @intCast(i * 7919 % rows_max + 1);
}

fn perSecond(io: Io, start: Io.Timestamp, count: u64) u64 {
    const elapsed_us: u64 = @intCast(start.durationTo(Io.Clock.awake.now(io)).toMicroseconds());
    return count * std.time.us_per_s / @max(1, elapsed_us);
}

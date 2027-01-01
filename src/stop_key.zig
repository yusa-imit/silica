//! Ctrl+C stops the statement that runs, and not the shell. While none runs, only the second one
//! ends the shell, so that nobody loses a transaction by a key that came too late.

const std = @import("std");
const builtin = @import("builtin");
const posix = std.posix;

const Database = @import("silica").Database;

/// What runs a statement. The signal comes at any time, so it can only be a global.
var running: std.atomic.Value(?*Database) = .init(null);
var is_pressed: std.atomic.Value(bool) = .init(false);

/// From now on, the key is for the shell. Not for one that reads a file: there it is about the
/// program that has started the shell.
pub fn use() void {
    if (builtin.os.tag == .windows) return;
    posix.sigaction(.INT, &.{
        .handler = .{ .handler = handle },
        .mask = posix.sigemptyset(),
        .flags = posix.SA.RESTART,
    }, null);
}

/// `db` runs a statement, up to `end`.
pub fn begin(db: *Database) void {
    forget();
    running.store(db, .release);
}

pub fn end() void {
    running.store(null, .release);
}

/// Whether the key came after `begin` or `forget`.
pub fn isPressed() bool {
    return is_pressed.load(.monotonic);
}

pub fn forget() void {
    is_pressed.store(false, .monotonic);
}

fn handle(signal: posix.SIG) callconv(.c) void {
    const was_pressed = is_pressed.swap(true, .monotonic);
    if (running.load(.acquire)) |db| return db.advisory_locks.stopFromSignal(db.io);
    if (!was_pressed) return;
    posix.sigaction(signal, &.{
        .handler = .{ .handler = posix.SIG.DFL },
        .mask = posix.sigemptyset(),
        .flags = 0,
    }, null);
    posix.raise(signal) catch {};
}

test "the key stops a statement" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const testing = std.testing;
    var before: posix.Sigaction = undefined; // SAFETY: `sigaction` fills it.
    posix.sigaction(.INT, null, &before);
    defer posix.sigaction(.INT, &before, null);
    use();
    var db: Database = try .open(testing.io, testing.allocator, ":memory:", .{});
    defer db.close();
    begin(&db);
    defer end();
    // One that comes before the statement is not about it.
    var is_over: std.atomic.Value(bool) = .init(false);
    const presser = try std.Thread.spawn(.{}, press, .{&is_over});
    defer presser.join();
    defer is_over.store(true, .monotonic);
    for ([_][]const u8{
        "SELECT pg_sleep(600)",
        "SELECT count(*) FROM generate_series(1, 1000000000000)",
    }) |statement| {
        var result = db.exec(statement) catch |err| {
            try testing.expectEqualStrings("57014", db.failure(err).sqlstate);
            continue;
        };
        defer result.close(testing.allocator);
        // The rows of a SELECT come one after the other.
        const failure = while (result.rows.?.next()) |row| {
            _ = row orelse return error.TestExpectedError;
        } else |err| err;
        try testing.expectEqualStrings("57014", db.failure(failure).sqlstate);
    }
}

fn press(is_over: *const std.atomic.Value(bool)) void {
    while (!is_over.load(.monotonic)) {
        std.testing.io.sleep(.fromMilliseconds(5), .awake) catch return;
        posix.raise(.INT) catch return;
    }
}

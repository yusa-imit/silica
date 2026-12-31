//! `silica restore`: shows what an archive has, or makes a database out of it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const assert = std.debug.assert;

const silica = @import("silica");
const cast = silica.cast;
const Moment = silica.archive_files.Moment;
const restore = silica.restore;

pub const Arguments = struct {
    /// The archive, and the new database.
    names: []const []const u8,
    until: []const u8 = "",
};

/// Ends the process if it fails.
pub fn run(
    init: std.process.Init,
    stdout: *Io.Writer,
    stderr: *Io.Writer,
    arguments: Arguments,
) !void {
    const arena = init.arena.allocator();
    if (runOn(init.io, arena, stdout, stderr, arguments)) |_| {
        return stdout.flush();
    } else |err| {
        if (err != error.Told) stderr.print("error: {s}\n", .{describe(err)}) catch {};
        stderr.flush() catch {};
        std.process.exit(1);
    }
}

/// After `error.Told`, `stderr` has what is wrong. `arena` must be one.
pub fn runOn(
    io: Io,
    arena: Allocator,
    stdout: *Io.Writer,
    stderr: *Io.Writer,
    arguments: Arguments,
) !void {
    const names = arguments.names;
    if (names.len == 0 or names.len > 2 or (names.len == 1 and arguments.until.len > 0)) {
        try stderr.writeAll(
            "error: use it like this: silica restore <archive> [<new database> [--until <time>]]\n",
        );
        return error.Told;
    }
    if (names.len == 1) return show(io, arena, stdout, names[0]);
    assert(names.len == 2);
    const until: ?Moment = if (arguments.until.len == 0)
        null
    else
        cast.toInstant(.{ .text = arguments.until }) catch {
            try stderr.print("error: \"{s}\" is no time like 2027-01-31 09:30:00+09\n", .{
                arguments.until,
            });
            return error.Told;
        };
    var work: restore.Restore = .{
        .io = io,
        .gpa = std.heap.smp_allocator,
        .archive_path = names[0],
        .target_path = names[1],
        .until = until,
    };
    work.run() catch |err| {
        if (err != error.ChangesDamaged) return err;
        try stderr.print("error: the archive is damaged after {0s}. Up to there it can be " ++
            "restored: --until '{0s}'\n", .{try timeText(arena, work.reached)});
        return error.Told;
    };
    try stdout.print("{s} is the database as it was at {s}.\n", .{
        names[1], try timeText(arena, work.reached),
    });
}

fn show(io: Io, arena: Allocator, stdout: *Io.Writer, path: []const u8) !void {
    const all = try restore.spans(io, arena, path);
    if (all.len == 0) return error.NoArchive;
    try stdout.writeAll("The database can be restored as it was at any time\n");
    for (all) |*span| try stdout.print("  from {s} to {s} ({Bi:.1})\n", .{
        try timeText(arena, span.first), try timeText(arena, span.last), span.bytes,
    });
}

fn timeText(arena: Allocator, moment: Moment) ![]const u8 {
    return cast.formatInstant(arena, moment, .shortest);
}

fn describe(err: anyerror) []const u8 {
    return switch (err) {
        error.NoArchive => "there is no copy of a database in the directory",
        error.FileNotFound, error.NotDir => "there is no such directory",
        error.BeforeArchive => "the archive begins later. Without a new database, " ++
            "silica restore <archive> shows what it has",
        error.PathAlreadyExists => "there is already a file by the name of the new database, " ++
            "or one with the log of such a database",
        error.Corrupted => "the archive is damaged",
        error.NoSpaceLeft => "there is not enough space for the new database",
        error.AccessDenied => "access is denied",
        else => @errorName(err),
    };
}

// ── Tests ────────────────────────────

const testing = std.testing;

/// What `silica restore` prints, and what it says about mistakes.
fn output(arena: Allocator, names: []const []const u8, until: []const u8) ![2][]const u8 {
    var stdout: Io.Writer.Allocating = .init(arena);
    var stderr: Io.Writer.Allocating = .init(arena);
    const arguments: Arguments = .{ .names = names, .until = until };
    runOn(testing.io, arena, &stdout.writer, &stderr.writer, arguments) catch |err| {
        if (err != error.Told) return err;
        try testing.expect(stderr.written().len > 0);
    };
    return .{ stdout.written(), stderr.written() };
}

test "restore shows what an archive has, and makes a database out of it" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const root = try tmp.dir.realPathFileAlloc(io, ".", arena);
    const archive_path = try std.fs.path.join(arena, &.{ root, "archive" });
    var moments: [2]Moment = undefined;
    {
        const path = try std.fs.path.join(arena, &.{ root, "shop.db" });
        var db: silica.engine.Database = try .open(io, testing.allocator, path, .{});
        defer db.close();
        const options: silica.archive.Options = .{ .path = archive_path };
        const archive: *silica.archive.Archive =
            try .open(testing.allocator, io, db.storage, options);
        for (&moments, [_][]const u8{ "CREATE TABLE a (id INTEGER)", "DROP TABLE a" }) |*at, sql| {
            _ = try db.execSQL(sql);
            try archive.step();
            at.* = archive.current.?.last_moment;
        }
    }
    const first = try timeText(arena, moments[0]);
    const last = try timeText(arena, moments[1]);
    const new_path = try std.fs.path.join(arena, &.{ root, "new.db" });

    const names = [_][]const u8{ archive_path, new_path };
    const told = try std.fmt.allocPrint(arena, "{s} is the database as it was at {s}.\n", .{
        new_path, first,
    });
    try testing.expectEqualStrings(told, (try output(arena, &names, first))[0]);
    try testing.expectError(error.PathAlreadyExists, output(arena, &names, first));
    var db: silica.engine.Database = try .open(io, testing.allocator, new_path, .{});
    defer db.close();
    _ = try db.execSQL("INSERT INTO a VALUES (1)");

    const shown = (try output(arena, names[0..1], ""))[0];
    const span = try std.fmt.allocPrint(arena, "\n  from {s} to {s} (", .{ first, last });
    try testing.expect(std.mem.find(u8, shown, span) != null);
    try testing.expectError(error.NoArchive, output(arena, &.{root}, ""));
}

test "wrong arguments for restore" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const Case = struct { names: []const []const u8, until: []const u8, message: []const u8 };
    const usage = "error: use it like this: silica restore <archive> [<new database> " ++
        "[--until <time>]]\n";
    for ([_]Case{
        .{ .names = &.{}, .until = "", .message = usage },
        .{ .names = &.{ "a", "b", "c" }, .until = "", .message = usage },
        .{ .names = &.{"a"}, .until = "2027-01-31", .message = usage },
        .{
            .names = &.{ "a", "b" },
            .until = "noon",
            .message = "error: \"noon\" is no time like 2027-01-31 09:30:00+09\n",
        },
    }) |case| {
        const stdout, const stderr = try output(arena.allocator(), case.names, case.until);
        try testing.expectEqualStrings("", stdout);
        try testing.expectEqualStrings(case.message, stderr);
    }
}

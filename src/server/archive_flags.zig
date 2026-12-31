//! The arguments with which a server writes an archive of its database (`archiver.zig`).

const std = @import("std");
const sailor = @import("sailor");
const silica = @import("silica");
const Options = @import("archiver.zig").Options;

const Writer = std.Io.Writer;

pub const definitions = [_]sailor.arg.FlagDef{
    .{
        .name = "archive",
        .type = .string,
        .help = "Directory for an archive of the database, to restore it as it was at any time",
    },
    .{
        .name = "archive-interval",
        .type = .string,
        .help = "How often the archive gets what has changed (default: 1s)",
    },
    .{
        .name = "archive-copy",
        .type = .string,
        .help = "How often the archive gets a whole copy of the database (default: 1d)",
    },
    .{
        .name = "archive-keep",
        .type = .string,
        .help = "How far back the archive goes, or forever (default: 7d)",
    },
    .{
        .name = "until",
        .type = .string,
        .help = "With restore: the last time whose changes are in, in UTC if it has no offset",
    },
};

const day_ms = 24 * 60 * 60 * 1000;
const interval_ms_max = day_ms;
const age_ms_max = 100 * 366 * day_ms;

/// Returns null for a server without an archive. If something is wrong with the arguments,
/// `problem` has a sentence about it. `flags` is a parser of sailor.
pub fn read(flags: anytype, problem: *Writer) !?Options {
    const path = flags.getString("archive", "");
    const interval_ms = try time(flags, "archive-interval", "1s", 10, interval_ms_max, problem);
    const copy_ms = try time(flags, "archive-copy", "1d", 1000, age_ms_max, problem);
    const keep_ms: ?i64 = if (std.mem.eql(u8, flags.getString("archive-keep", "7d"), "forever"))
        null
    else
        try time(flags, "archive-keep", "7d", 0, age_ms_max, problem);
    if (path.len == 0) return null;
    return .{
        .archive = .{
            .path = path,
            .copy_age_max_micros = copy_ms * 1000,
            .keep_micros = if (keep_ms) |ms| ms * 1000 else null,
        },
        .interval_ms = @intCast(interval_ms),
    };
}

fn time(
    flags: anytype,
    comptime name: []const u8,
    default: []const u8,
    min: i64,
    max: i64,
    problem: *Writer,
) !i64 {
    const text = flags.getString(name, default);
    if (silica.config_manager.parseMilliseconds(text)) |milliseconds| {
        if (milliseconds >= min and milliseconds <= max) return milliseconds;
    } else |_| {}
    try problem.print("{s} has to be a time from {d}ms to {d}d, like 500ms, 10s, 12h or 7d", .{
        name, min, @divFloor(max, day_ms),
    });
    return error.InvalidOptions;
}

/// Why the archive could not be opened, or null if it is something else.
pub fn describe(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.ArchiveInUse => "Another server writes to the archive",
        error.ArchiveOfOther => "The archive is of another database, whose path is in its file " ++
            "\"database\". If that is this one, which was moved, delete the file",
        error.NotDir => "The archive has to be a directory",
        else => null,
    };
}

const testing = std.testing;

fn expectRead(expected: ?Options, comptime text: []const u8, args: []const []const u8) !void {
    var flags = sailor.arg.Parser(&definitions).init(testing.allocator);
    defer flags.deinit();
    try flags.parse(args);
    var problem: Writer.Allocating = .init(testing.allocator);
    defer problem.deinit();
    if (text.len > 0) {
        try testing.expectError(error.InvalidOptions, read(&flags, &problem.writer));
        return testing.expectEqualStrings(text, problem.written());
    }
    try testing.expectEqualDeep(expected, try read(&flags, &problem.writer));
}

test "the arguments for an archive" {
    try expectRead(null, "", &.{});
    const day = 24 * 60 * 60 * 1_000_000;
    try expectRead(.{
        .archive = .{ .path = "a", .copy_age_max_micros = day, .keep_micros = 7 * day },
        .interval_ms = 1000,
    }, "", &.{"--archive=a"});
    try expectRead(.{
        .archive = .{ .path = "a", .copy_age_max_micros = day / 2, .keep_micros = null },
        .interval_ms = 250,
    }, "", &.{
        "--archive=a", "--archive-interval=250ms", "--archive-copy=12h", "--archive-keep=forever",
    });
    const wrong = "archive-interval has to be a time from 10ms to 1d, like 500ms, 10s, 12h or 7d";
    for ([_][]const u8{ "1ms", "2d", "often", "-1s", "" }) |value| {
        const arg = try std.mem.concat(testing.allocator, u8, &.{ "--archive-interval=", value });
        defer testing.allocator.free(arg);
        try expectRead(null, wrong, &.{ "--archive=a", arg });
    }
}

//! The files of a database, for tests: `<path>`, and the log in the directory `<path>-wal` while it
//! is open or after its process was killed.

const std = @import("std");
const Io = std.Io;

const io = std.testing.io;
const gpa = std.testing.allocator;

/// Makes `to` a database as another process finds `from` when its process is killed now.
pub fn copy(from: []const u8, to: []const u8) !void {
    const cwd = Io.Dir.cwd();
    try delete(to);
    try cwd.copyFile(from, cwd, to, io, .{});
    const log = try logPath(from);
    defer gpa.free(log);
    const log_copy = try logPath(to);
    defer gpa.free(log_copy);
    const source = cwd.openDir(io, log, .{ .iterate = true }) catch |err| {
        return if (err == error.FileNotFound) {} else err;
    };
    defer source.close(io);
    try cwd.createDirPath(io, log_copy);
    const target = try cwd.openDir(io, log_copy, .{});
    defer target.close(io);
    var entries = source.iterate();
    while (try entries.next(io)) |entry| {
        try source.copyFile(entry.name, target, entry.name, io, .{});
    }
}

pub fn delete(path: []const u8) !void {
    const cwd = Io.Dir.cwd();
    const log = try logPath(path);
    defer gpa.free(log);
    try cwd.deleteTree(io, log);
    cwd.deleteFile(io, path) catch |err| if (err != error.FileNotFound) return err;
}

/// The caller frees it.
pub fn logPath(path: []const u8) ![]u8 {
    return std.mem.concat(gpa, u8, &.{ path, "-wal" });
}

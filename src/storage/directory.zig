//! The names of files survive a power cut only when their directory is on the disk. A sync of the
//! file does not do that.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;

/// Waits until the names in the directory are on the disk.
pub fn sync(io: Io, dir: Io.Dir) !void {
    // Windows cannot do this, and does not need it.
    if (builtin.os.tag == .windows) return;
    const file: Io.File = .{ .handle = dir.handle, .flags = .{ .nonblocking = false } };
    try file.sync(io);
}

/// Creates a directory, and those above it, unless they are there. Waits until their names are on
/// the disk.
pub fn create(io: Io, path: []const u8) !void {
    if (try Io.Dir.cwd().createDirPathStatus(io, path, .default_dir) == .existed) return;
    var name: ?[]const u8 = path;
    while (name) |some| : (name = std.fs.path.dirname(some)) try syncParentOf(io, some);
}

/// Waits until the name `path` is on the disk.
pub fn syncParentOf(io: Io, path: []const u8) !void {
    const name = std.fs.path.dirname(path) orelse ".";
    // Without `iterate`, some systems give a handle that cannot be synced.
    const dir = Io.Dir.cwd().openDir(io, name, .{ .iterate = true }) catch |err| switch (err) {
        // A directory can allow new files and not allow to be read. SQLite goes on as well.
        error.AccessDenied, error.PermissionDenied => return,
        else => return err,
    };
    defer dir.close(io);
    try sync(io, dir);
}

//! An `Io` for tests whose disk fails when the test says so.
//!
//! Everything goes on to `std.testing.io`. The calls that change a file are counted, and those in
//! a chosen range fail: a write stops halfway as on a full disk, an fsync reports an I/O error.
//!
//! The functions of an `Io` get the `userdata` of `std.testing.io`, not that of the test. So the
//! disk in use is a thread-local variable, and the database has to stay on the thread of the test.

const std = @import("std");
const Io = std.Io;
const real_io = std.testing.io;

threadlocal var active: ?*FaultyDisk = null;

pub const FaultyDisk = struct {
    vtable: Io.VTable,
    /// How many calls have changed a file, or tried to, since `failNext`.
    call_count: usize = 0,
    /// The calls from `first_failure` up to `end_of_failures` fail.
    first_failure: usize = 0,
    end_of_failures: usize = 0,
    /// Whether the file system can give a file a second name.
    has_links: bool = true,
    /// Nothing fails or counts for now.
    is_paused: bool = false,

    pub fn init() FaultyDisk {
        var vtable = real_io.vtable.*;
        vtable.dirCreateFile = createFile;
        vtable.dirCreateDir = createDir;
        vtable.dirDeleteFile = deleteFile;
        vtable.dirHardLink = hardLink;
        vtable.dirRename = rename;
        vtable.fileWritePositional = writePositional;
        vtable.fileSetLength = setLength;
        vtable.fileSync = sync;
        return .{ .vtable = vtable };
    }

    /// Use this disk in the current thread until `deinit`.
    pub fn io(self: *FaultyDisk) Io {
        std.debug.assert(active == null or active == self);
        active = self;
        return .{ .userdata = real_io.userdata, .vtable = &self.vtable };
    }

    pub fn deinit(self: *FaultyDisk) void {
        if (active == self) active = null;
        self.* = undefined;
    }

    /// Skip `skip_count` calls from now, and let the `fail_count` calls after them fail.
    pub fn failNext(self: *FaultyDisk, skip_count: usize, fail_count: usize) void {
        self.call_count = 0;
        self.first_failure = skip_count;
        self.end_of_failures = skip_count +| fail_count;
    }

    pub fn heal(self: *FaultyDisk) void {
        self.failNext(0, 0);
    }

    /// Whether a call has failed since `failNext`.
    pub fn hasFailed(self: *const FaultyDisk) bool {
        return self.end_of_failures > self.first_failure and
            self.call_count > self.first_failure;
    }

    fn nextFails() bool {
        const disk = active.?;
        if (disk.is_paused) return false;
        defer disk.call_count += 1;
        return disk.call_count >= disk.first_failure and disk.call_count < disk.end_of_failures;
    }

    fn createFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        options: Io.Dir.CreateFileOptions,
    ) Io.File.OpenError!Io.File {
        if (nextFails()) return error.NoSpaceLeft;
        return real_io.vtable.dirCreateFile(userdata, dir, path, options);
    }

    fn createDir(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
        permissions: Io.Dir.Permissions,
    ) Io.Dir.CreateDirError!void {
        if (nextFails()) return error.NoSpaceLeft;
        return real_io.vtable.dirCreateDir(userdata, dir, path, permissions);
    }

    fn deleteFile(
        userdata: ?*anyopaque,
        dir: Io.Dir,
        path: []const u8,
    ) Io.Dir.DeleteFileError!void {
        if (nextFails()) return error.FileSystem;
        return real_io.vtable.dirDeleteFile(userdata, dir, path);
    }

    fn hardLink(
        userdata: ?*anyopaque,
        old_dir: Io.Dir,
        old_path: []const u8,
        new_dir: Io.Dir,
        new_path: []const u8,
        options: Io.Dir.HardLinkOptions,
    ) Io.Dir.HardLinkError!void {
        if (!active.?.has_links) return error.OperationUnsupported;
        if (nextFails()) return error.NoSpaceLeft;
        const next = real_io.vtable.dirHardLink;
        return next(userdata, old_dir, old_path, new_dir, new_path, options);
    }

    fn rename(
        userdata: ?*anyopaque,
        old_dir: Io.Dir,
        old_path: []const u8,
        new_dir: Io.Dir,
        new_path: []const u8,
    ) Io.Dir.RenameError!void {
        if (nextFails()) return error.NoSpaceLeft;
        return real_io.vtable.dirRename(userdata, old_dir, old_path, new_dir, new_path);
    }

    fn writePositional(
        userdata: ?*anyopaque,
        file: Io.File,
        header: []const u8,
        data: []const []const u8,
        splat: usize,
        offset: u64,
    ) Io.File.WritePositionalError!usize {
        std.debug.assert(header.len == 0 and data.len == 1 and splat == 1);
        if (nextFails()) {
            const half = data[0][0 .. data[0].len / 2];
            if (half.len > 0) try file.writePositionalAll(real_io, half, offset);
            return error.NoSpaceLeft;
        }
        return real_io.vtable.fileWritePositional(userdata, file, header, data, splat, offset);
    }

    fn setLength(
        userdata: ?*anyopaque,
        file: Io.File,
        length: u64,
    ) Io.File.SetLengthError!void {
        if (nextFails()) return error.InputOutput;
        return real_io.vtable.fileSetLength(userdata, file, length);
    }

    fn sync(userdata: ?*anyopaque, file: Io.File) Io.File.SyncError!void {
        if (nextFails()) return error.InputOutput;
        return real_io.vtable.fileSync(userdata, file);
    }
};

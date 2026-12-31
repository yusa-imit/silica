//! Makes a database out of an archive (`files.zig`), as it was at one of the moments when the
//! archive looked at it. The archive stays as it is, and a server can write to it meanwhile.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const assert = std.debug.assert;

const directory = @import("../storage/directory.zig");
const files = @import("files.zig");
const Moment = files.Moment;
const Names = files.Names;
const Steps = files.Steps;
const Storage = @import("../storage/storage.zig").Storage;
const Store = @import("strata").store.Store;
const Transaction = @import("strata").store.Transaction;

/// A copy in the archive, and up to which moment it can be brought.
pub const Span = struct {
    names: Names,
    first: Moment,
    last: Moment,
    /// Of both files.
    bytes: u64,
};

/// What can be restored, from the oldest copy to the newest.
pub fn spans(io: Io, arena: Allocator, path: []const u8) ![]const Span {
    const dir = try Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var all: std.ArrayList(Span) = .empty;
    for (try files.list(io, arena, dir, null)) |*names| {
        const file = try dir.openFile(io, &names.changes, .{});
        defer file.close(io);
        var steps: Steps = try .init(io, file);
        try steps.goToEnd(arena);
        const copy_bytes = (try dir.statFile(io, &names.copy, .{})).size;
        try all.append(arena, .{
            .names = names.*,
            .first = steps.head.moment,
            .last = steps.moment,
            .bytes = steps.end + copy_bytes,
        });
    }
    return all.items;
}

/// Brings a database back.
pub const Restore = struct {
    io: Io,
    gpa: Allocator,
    archive_path: []const u8,
    /// The new database. There must be nothing by that name.
    target_path: []const u8,
    /// Null for the last moment that the archive has.
    until: ?Moment = null,
    /// The moment that the database is brought to, also after `error.ChangesDamaged`.
    reached: Moment = 0,

    pub fn run(self: *Restore) !void {
        const io = self.io;
        const cwd = Io.Dir.cwd();
        var arena: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena.deinit();
        try expectNothing(io, self.target_path);
        // After a crash, the log of a database that was deleted can still be there.
        try expectNothing(io, try logPathOf(arena.allocator(), self.target_path));
        const dir = try cwd.openDir(io, self.archive_path, .{ .iterate = true });
        defer dir.close(io);
        const names = try self.copyFor(try files.list(io, arena.allocator(), dir, null));
        const part_path = try std.mem.concat(arena.allocator(), u8, &.{
            self.target_path, "-restoring",
        });
        // One of these can be there from a run that was stopped.
        cwd.deleteFile(io, part_path) catch |err| if (err != error.FileNotFound) return err;
        const log_path = try logPathOf(arena.allocator(), part_path);
        try cwd.deleteTree(io, log_path);
        errdefer cwd.deleteFile(io, part_path) catch {};
        errdefer cwd.deleteTree(io, log_path) catch {};
        try self.copyFile(dir, &names.copy, part_path);
        const file = try dir.openFile(io, &names.changes, .{});
        defer file.close(io);
        var steps: Steps = try .init(io, file);
        try self.bringTo(&steps, part_path);
        // It stays if not all of it could be written to the file.
        expectNothing(io, log_path) catch return error.InputOutput;
        try cwd.rename(part_path, cwd, self.target_path, io);
        try directory.syncParentOf(io, self.target_path);
    }

    fn expectNothing(io: Io, path: []const u8) !void {
        if (Io.Dir.cwd().access(io, path, .{})) |_| {
            return error.PathAlreadyExists;
        } else |err| if (err != error.FileNotFound) return err;
    }

    fn logPathOf(arena: Allocator, path: []const u8) ![]const u8 {
        return std.mem.concat(arena, u8, &.{ path, "-wal" });
    }

    /// The last copy that is not too new.
    fn copyFor(self: *const Restore, copies: []const Names) !*const Names {
        if (copies.len == 0) return error.NoArchive;
        const until = self.until orelse return &copies[copies.len - 1];
        const limit: Names = .of(@max(until, 0));
        var index = copies.len;
        while (index > 0) {
            index -= 1;
            if (!Names.isBefore({}, limit, copies[index])) return &copies[index];
        }
        return error.BeforeArchive;
    }

    /// It is on the disk afterwards.
    fn copyFile(self: *const Restore, dir: Io.Dir, name: []const u8, path: []const u8) !void {
        const io = self.io;
        const source = try dir.openFile(io, name, .{});
        defer source.close(io);
        const target = try Io.Dir.cwd().createFile(io, path, .{ .exclusive = true });
        defer target.close(io);
        const buffer = try self.gpa.alloc(u8, 1 << 20);
        defer self.gpa.free(buffer);
        var at: u64 = 0;
        while (true) {
            const length = try source.readPositionalAll(io, buffer, at);
            if (length == 0) break;
            try target.writePositionalAll(io, buffer[0..length], at);
            at += length;
        }
        try target.sync(io);
    }

    /// Makes the changes in the copy at `path`.
    fn bringTo(self: *Restore, steps: *Steps, path: []const u8) !void {
        const io = self.io;
        const storage: *Storage = try .open(io, self.gpa, path, .{
            .page_size = steps.head.page_size,
            .cache_pages = 4096,
            .is_durable = true,
            // Its commits do not wait for the disk one by one.
            .is_of_group = true,
            .is_exclusive = true,
            .write_back_pages = 16 * 1024,
        });
        defer storage.close(io);
        self.reached = steps.head.moment;
        while (try steps.next()) |step| {
            if (self.until) |until| if (step.moment > until) break;
            self.makeStep(&storage.store, .of(steps, &step)) catch |err| switch (err) {
                error.Corrupted => return error.ChangesDamaged,
                else => return err,
            };
            self.reached = step.moment;
            if (storage.store.is_write_back_due()) storage.store.write_back_log(io);
        }
        try storage.store.sync(io);
        const note = try storage.readNote(io);
        if (!std.mem.allEqual(u8, &note, 0)) try storage.leaveGroup(io);
    }

    fn makeStep(self: *Restore, store: *Store, all: files.Parts) !void {
        var parts = all;
        defer parts.deinit(self.gpa);
        var tx: Transaction = undefined; // SAFETY: `begin_write` fills it in.
        try store.begin_write(&tx, self.io, .none);
        errdefer tx.rollback(self.io);
        while (try parts.next(self.gpa)) |bytes| try tx.apply_changes(self.io, bytes);
        try tx.commit(self.io);
        assert(parts.at == parts.end);
    }
};

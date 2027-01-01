//! Writes an archive of a database that is open: a copy of it now and then, and in between what has
//! changed since the last look. `files.zig` has the form, and `restore.zig` makes a database out of
//! it as it was at any of these looks.
//!
//! Nobody waits for the archive. A `step` looks at the last commit and writes how the pages differ
//! from those of the step before, so a page that has changed a hundred times since is there once.
//! Between two steps the archive reads the commit of the first one, and so the log keeps what comes
//! after it. That is why the database need not remember anything for the archive, and why the log
//! grows while the archive cannot be written. If it gets too long, the archive gives up and begins
//! with a new copy later.
//!
//! When the database is opened, the archive goes on where it was, if it has the last commit. It has
//! it after a clean end. After a crash some commits can be missing, and then it takes a new copy.
//!
//! Thread-safety: one thread at a time.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const assert = std.debug.assert;
const log = std.log.scoped(.archive);

const crc32c = @import("strata").codec.crc32c;
const directory = @import("../storage/directory.zig");
const files = @import("files.zig");
const Moment = files.Moment;
const Names = files.Names;
const Record = files.Record;
const Snapshot = @import("strata").store.Snapshot;
const Store = @import("strata").store.Store;
const Storage = @import("../storage/storage.zig").Storage;
const Uncancelable = @import("../util/uncancelable.zig").Uncancelable;
const Usage = @import("../tx/usage.zig").Usage;

pub const Options = struct {
    /// The directory of the archive. It is created if it is not there.
    path: []const u8 = "",
    /// How far back one can go. Older copies are deleted. Null keeps all of them.
    keep_micros: ?i64 = null,
    /// A new copy is made when the last one is older than this, if anything has changed.
    copy_age_max_micros: i64 = 24 * 60 * 60 * 1_000_000,
    /// And when the changes since take more bytes than this and than the copy.
    changes_bytes_min: u64 = 64 << 20,
    /// The archive gives up when it falls behind so far.
    log_bytes_max: u64 = 1 << 30,
};

/// The most bytes in one part of a step.
const part_bytes_max = 4 << 20;

pub const Archive = struct {
    io: Io,
    gpa: Allocator,
    store: *Store,
    /// Hears how far the archive is.
    usage: *Usage,
    options: Options,
    dir: Io.Dir,
    /// See `claim`.
    owner: Io.File,
    /// Null before the first copy, and after the archive has given up.
    current: ?Current = null,
    /// For the parts of a step.
    bytes: std.ArrayList(u8) = .empty,

    /// The copy that gets the changes.
    const Current = struct {
        /// The last commit that is in the archive.
        snapshot: Snapshot,
        file: Io.File,
        /// How long the file is without a step that failed.
        end: u64,
        copy_moment: Moment,
        copy_bytes: u64,
        last_moment: Moment,
    };

    /// Has to come before anybody changes the database, for only so the archive can go on with its
    /// last copy. It is closed with the last session of `storage`, and `options.path` has to stay
    /// as long.
    pub fn open(gpa: Allocator, io: Io, storage: *Storage, options: Options) !*Archive {
        assert(storage.follower == null);
        const cwd = Io.Dir.cwd();
        try directory.create(io, options.path);
        const dir = try cwd.openDir(io, options.path, .{ .iterate = true });
        errdefer dir.close(io);
        const owner = try claim(io, gpa, dir, storage.path);
        errdefer owner.close(io);
        const self = try gpa.create(Archive);
        errdefer gpa.destroy(self);
        self.* = .{
            .io = io,
            .gpa = gpa,
            .store = &storage.store,
            .usage = &storage.usage,
            .options = options,
            .dir = dir,
            .owner = owner,
        };
        try self.goOnIfPossible();
        storage.follower = .{ .context = self, .vtable = &.{ .finish = finish, .close = close } };
        return self;
    }

    /// Writes down whose archive it is, or compares that. Nobody else can write to it as long as
    /// the file is open. If a power cut has damaged the file, it is written again.
    fn claim(io: Io, gpa: Allocator, dir: Io.Dir, database_path: []const u8) !Io.File {
        const file = dir.createFile(io, "database", .{
            .read = true,
            .truncate = false,
            .lock = .exclusive,
            .lock_nonblocking = true,
        }) catch |err| return if (err == error.WouldBlock) error.ArchiveInUse else err;
        errdefer file.close(io);
        const text = try std.fmt.allocPrint(gpa, "{s}\n{x:0>8}\n", .{
            database_path, crc32c.checksum(database_path),
        });
        defer gpa.free(text);
        const length = @min(try file.length(io), Io.Dir.max_path_bytes + text.len);
        const found = try gpa.alloc(u8, length);
        defer gpa.free(found);
        if (try file.readPositionalAll(io, found, 0) < found.len) return error.Corrupted;
        if (std.mem.eql(u8, found, text)) return file;
        const end = found.len -| "\n00000000\n".len;
        const checksum = std.mem.trim(u8, found[end..], "\n");
        const number = std.fmt.parseInt(u32, checksum, 16) catch null;
        if (number == crc32c.checksum(found[0..end])) return error.ArchiveOfOther;
        try file.writePositionalAll(io, text, 0);
        try file.setLength(io, text.len);
        try file.sync(io);
        return file;
    }

    /// The archive gets what is missing, if that is possible, and reads nothing any more.
    fn finish(context: *anyopaque) void {
        const self: *Archive = @ptrCast(@alignCast(context));
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        if (self.current == null) return;
        self.takeStep() catch |err| {
            log.warn("the archive misses the last changes: {t}", .{err});
            return self.release();
        };
        self.current.?.snapshot.end(self.io);
    }

    fn close(context: *anyopaque, lsn: files.Lsn) void {
        const self: *Archive = @ptrCast(@alignCast(context));
        const io = self.io;
        const guard: Uncancelable = .begin(io);
        defer guard.end();
        if (self.current) |*current| {
            self.writeClosed(current, lsn) catch |err|
                log.warn("the archive will begin with a new copy: {t}", .{err});
            current.file.close(io);
        }
        self.bytes.deinit(self.gpa);
        self.owner.close(io);
        self.dir.close(io);
        self.gpa.destroy(self);
    }

    /// Takes what has changed since the last call into the archive. After an error the archive is
    /// as it was, and the next call tries it again.
    pub fn step(self: *Archive) !void {
        self.goForward() catch |err| {
            if (err != error.Canceled) self.noteFailure();
            return err;
        };
        self.usage.noteArchived(self.io, self.current.?.snapshot.lsn);
    }

    fn noteFailure(self: *Archive) void {
        var snapshot = self.store.begin_read(self.io) catch return;
        defer snapshot.end(self.io);
        self.usage.noteArchiveFailure(self.io, snapshot.lsn);
    }

    fn goForward(self: *Archive) !void {
        if (self.current == null) return self.copy();
        {
            const guard: Uncancelable = .begin(self.io);
            defer guard.end();
            self.takeStep() catch |err| {
                self.giveUpIfLate();
                return err;
            };
        }
        if (self.isCopyDue()) try self.copy();
    }

    /// Goes on with the last copy, if it was brought to the last commit of the database. Otherwise
    /// the first step makes a new one.
    fn goOnIfPossible(self: *Archive) !void {
        assert(self.current == null);
        self.goOn() catch |err| switch (err) {
            error.NoArchive => {},
            error.Corrupted, error.CommitsMissing => log.info(
                "the archive does not have the last commits: it needs a new copy",
                .{},
            ),
            else => return err,
        };
    }

    fn goOn(self: *Archive) !void {
        var arena: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena.deinit();
        const io = self.io;
        const copies = try files.list(io, arena.allocator(), self.dir, null);
        if (copies.len == 0) return error.NoArchive;
        const names = &copies[copies.len - 1];
        const file = try self.dir.openFile(io, &names.changes, .{ .mode = .read_write });
        errdefer file.close(io);
        var steps: files.Steps = try .init(io, file);
        try steps.goToEnd(self.gpa);
        var snapshot = try self.store.begin_read(io);
        errdefer snapshot.end(io);
        if (snapshot.lsn != steps.lsn) return error.CommitsMissing;
        if (steps.head.page_size != self.store.page_size) return error.CommitsMissing;
        self.current = .{
            .snapshot = snapshot,
            .file = file,
            .end = steps.end,
            .copy_moment = steps.head.moment,
            .copy_bytes = (try self.dir.statFile(io, &names.copy, .{})).size,
            .last_moment = steps.moment,
        };
    }

    fn isCopyDue(self: *const Archive) bool {
        const current = &self.current.?;
        const options = &self.options;
        if (current.end == files.Head.size) return false;
        const age = current.last_moment - current.copy_moment;
        return age > options.copy_age_max_micros or
            current.end > @max(options.changes_bytes_min, current.copy_bytes);
    }

    /// Makes a new copy, which gets the changes from now on, and deletes those that nobody needs
    /// any more. The last step of the copy before leads to the same commit.
    fn copy(self: *Archive) !void {
        const io = self.io;
        var snapshot = try self.store.begin_read(io);
        errdefer snapshot.end(io);
        const before = if (self.current) |*current| current.last_moment else 0;
        const moment = @max(files.now(io), before + 1);
        const names: Names = .of(moment);
        const policy = self.store.options.sync_policy;
        try snapshot.copy_to(io, self.dir, &names.copy, if (policy == .none) .fsync else policy);
        errdefer self.dir.deleteFile(io, &names.copy) catch {};

        const guard: Uncancelable = .begin(io);
        defer guard.end();
        const file = try self.dir.createFile(io, &names.changes, .{ .read = true });
        errdefer {
            file.close(io);
            self.dir.deleteFile(io, &names.changes) catch {};
        }
        const head: files.Head =
            .{ .page_size = self.store.page_size, .lsn = snapshot.lsn, .moment = moment };
        try file.writePositionalAll(io, &head.encode(), 0);
        try file.sync(io);
        try directory.sync(io, self.dir);
        const copy_bytes = (try self.dir.statFile(io, &names.copy, .{})).size;
        self.release();
        self.current = .{
            .snapshot = snapshot,
            .file = file,
            .end = files.Head.size,
            .copy_moment = moment,
            .copy_bytes = copy_bytes,
            .last_moment = moment,
        };
        log.info("a new copy of the database is in {s}", .{self.options.path});
        self.deleteOld(moment) catch |err| log.warn("cannot delete old copies: {t}", .{err});
    }

    fn release(self: *Archive) void {
        const current = if (self.current) |*some| some else return;
        current.snapshot.end(self.io);
        current.file.close(self.io);
        self.current = null;
    }

    fn deleteOld(self: *Archive, moment: Moment) !void {
        var arena: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena.deinit();
        var others: std.ArrayList([]const u8) = .empty;
        const copies = try files.list(self.io, arena.allocator(), self.dir, &others);
        for (others.items) |name| try self.dir.deleteFile(self.io, name);
        const keep = self.options.keep_micros orelse return;
        // The last one before that moment has it.
        const first_kept: Names = .of(@max(moment - keep, 0));
        for (copies[0 .. copies.len - 1], copies[1..]) |*names, next| {
            if (Names.isBefore({}, first_kept, next)) return;
            // Without the first one, the second belongs to no copy.
            try self.dir.deleteFile(self.io, &names.changes);
            try self.dir.deleteFile(self.io, &names.copy);
        }
    }

    // ── Steps ──

    fn takeStep(self: *Archive) !void {
        const io = self.io;
        const current = &self.current.?;
        var snapshot = try self.store.begin_read(io);
        errdefer snapshot.end(io);
        if (snapshot.lsn == current.snapshot.lsn) return snapshot.end(io);
        // What a crash can still take away must not be in the archive, for other commits could
        // have the same numbers later.
        if (!self.store.options.is_commit_synced) try self.store.sync(io);
        // After the look: nobody has heard later of a commit that is in it.
        const moment = @max(files.now(io), current.last_moment + 1);
        // What a step that failed has left would come behind a shorter one.
        try current.file.setLength(io, current.end);
        var end = current.end;
        {
            var parts = try snapshot.changes_since(io, &current.snapshot);
            defer parts.deinit();
            self.bytes.clearRetainingCapacity();
            while (try parts.next(io, self.gpa, &self.bytes, part_bytes_max)) {
                end = try self.write(current.file, end, .part, self.bytes.items, 0, 0);
                self.bytes.clearRetainingCapacity();
            }
        }
        end = try self.write(current.file, end, .end, "", snapshot.lsn, moment);
        try current.file.sync(io);
        current.snapshot.end(io);
        current.snapshot = snapshot;
        current.end = end;
        current.last_moment = moment;
    }

    /// Returns where the next record begins.
    fn write(
        self: *Archive,
        file: Io.File,
        at: u64,
        kind: files.RecordKind,
        bytes: []const u8,
        lsn: files.Lsn,
        moment: Moment,
    ) !u64 {
        const record: Record = .{
            .kind = kind,
            .length = @intCast(bytes.len),
            .checksum = crc32c.checksum(bytes),
            .lsn = lsn,
            .moment = moment,
        };
        try file.writePositionalAll(self.io, &record.encode(), at);
        try file.writePositionalAll(self.io, bytes, at + Record.size);
        return at + Record.size + bytes.len;
    }

    fn writeClosed(self: *Archive, current: *Current, lsn: files.Lsn) !void {
        try current.file.setLength(self.io, current.end);
        current.end = try self.write(current.file, current.end, .closed, "", lsn, 0);
        try current.file.sync(self.io);
    }

    fn giveUpIfLate(self: *Archive) void {
        const disk = if (self.store.disk) |*some| some else return;
        if (disk.log_length() <= self.options.log_bytes_max) return;
        log.warn("the archive is too far behind: it will begin with a new copy", .{});
        self.release();
    }
};

test {
    _ = @import("archive_test.zig");
    _ = files;
}

//! Storage — an open database file, or a database in memory, shared by all sessions of this
//! process that have it open.
//!
//! The pages and their log belong to a store of strata (see `pages.zig`). While the database is
//! open, the log is in the directory `<database>-wal`. When the last session closes it, the file is
//! all there is.
//!
//! Thread-safety: `open` and `close` may come from any thread. `takeTransactionId` is only for the
//! session that has the transaction.

const std = @import("std");
const strata = @import("strata");
const btree = @import("btree.zig");
const file_info = @import("file_info.zig");
const AdvisoryLocks = @import("../tx/advisory_lock.zig").Locks;
const Channels = @import("../tx/notification.zig").Channels;
const page_mod = @import("page.zig");
const pages_mod = @import("pages.zig");
const quorum_mod = @import("quorum.zig");
const SchemaClock = @import("schema_clock.zig").SchemaClock;
const Statistics = @import("../tx/statement_statistics.zig").Statistics;
const Usage = @import("../tx/usage.zig").Usage;

const Allocator = std.mem.Allocator;
const FileInfo = file_info.FileInfo;
const Io = std.Io;
const Pages = pages_mod.Pages;
const Quorum = quorum_mod.Quorum;
const Lsn = strata.store.store.Lsn;
const Store = strata.store.Store;
const SyncPolicy = strata.file.file.SyncPolicy;
const assert = std.debug.assert;
const log = std.log.scoped(.storage);

pub const Options = struct {
    /// Of a new database. One that is there keeps its own.
    page_size: u32,
    /// Pages kept in memory for reading, and changed pages that a transaction keeps there.
    cache_pages: u32,
    /// Whether a commit waits until it is on the disk. Without, a commit survives the end of the
    /// process, but not a power cut.
    is_durable: bool,
    /// Whether it waits for the cache of the drive too, where the system can (`F_FULLFSYNC`).
    waits_for_drive: bool = false,
    /// Whether a server of a group opens it. Others must not change what the servers agree on. A
    /// commit survives a power cut only if `store.sync` was called after it.
    is_of_group: bool = false,
    /// Whether no other session may have the file open.
    is_exclusive: bool,
    /// With this many changed pages in the log, a commit copies them to the file.
    write_back_pages: u32,
};

/// Who has to stop reading before the store can be closed (`src/archive/archive.zig`).
pub const Follower = struct {
    context: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        /// The last commit is there. Afterwards the follower reads nothing.
        finish: *const fn (*anyopaque) void,
        /// The next one who opens the store finds this commit. The follower goes.
        close: *const fn (*anyopaque, Lsn) void,
    };
};

/// IDs are reserved in blocks, so that few transactions have to write them down. After a crash or
/// a `close` the rest of the block stays unused.
const transaction_id_block = 1024;

pub const Storage = struct {
    gpa: Allocator,
    store: Store,
    /// The directory of the file. The store uses it as long as it is open.
    dir: ?Io.Dir,
    /// Where the file is, or the name that a database in memory was opened with.
    path: []const u8,
    is_exclusive: bool,
    /// Null for a database in memory.
    open_file: ?*OpenFile = null,
    /// The last session to close it ends it.
    session_count: std.atomic.Value(u32) = .init(1),
    /// Only the session that has the transaction reads and changes this and the next one.
    next_transaction: u64,
    /// `Pages.quorum_token` of the transaction before.
    quorum_token: u64 = 0,
    /// The locks that applications make up.
    advisory_locks: AdvisoryLocks = .{},
    /// For LISTEN and NOTIFY.
    channels: Channels = .{},
    /// For `pg_stat_statements`.
    statistics: Statistics = .{},
    /// For the views about what the sessions do, such as `pg_stat_database`.
    usage: Usage,
    /// Moves with every commit of a session, or of another server, that changes the schema.
    schema_clock: SchemaClock = .{},
    /// Set if other servers have the same data, before any session that uses it is opened.
    quorum: ?Quorum = null,
    /// Set if somebody else reads the last commit all the time, such as an archive.
    follower: ?Follower = null,

    /// Opens or creates a database. Every `Storage` that is given out has to be closed.
    pub fn open(io: Io, gpa: Allocator, path: []const u8, options: Options) !*Storage {
        if (!page_mod.isValidPageSize(options.page_size)) return error.InvalidPageSize;
        if (std.mem.eql(u8, path, ":memory:")) return openMemory(io, gpa, path, options);

        const file = try OpenFile.enter(io, gpa, path);
        errdefer file.leave(io);
        file.lock.lockUncancelable(io);
        defer file.lock.unlock(io);

        if (file.storage) |storage| {
            if (options.is_exclusive or storage.is_exclusive) return error.FileLocked;
            storage.addSession();
            return storage;
        }
        // Sessions with allocators of their own can share it.
        const owner = if (options.is_exclusive) gpa else std.heap.smp_allocator;
        const storage = try openFile(io, owner, file.path, options);
        storage.open_file = file;
        file.storage = storage;
        return storage;
    }

    /// For one more session of the same database, which closes it too. The caller has a session,
    /// and keeps it open during the call.
    pub fn share(self: *Storage, io: Io) *Storage {
        if (self.open_file) |file| file.addUser(io);
        self.addSession();
        return self;
    }

    fn addSession(self: *Storage) void {
        const others = self.session_count.fetchAdd(1, .monotonic);
        assert(others >= 1);
    }

    fn removeSession(self: *Storage) enum { others_left, was_last } {
        const count = self.session_count.fetchSub(1, .acq_rel);
        assert(count >= 1);
        return if (count == 1) .was_last else .others_left;
    }

    /// Everything that was committed is on the disk already. When the file cannot be written now,
    /// the log keeps it for the next `open`.
    pub fn close(self: *Storage, io: Io) void {
        const file = self.open_file orelse {
            if (self.removeSession() == .was_last) self.destroy(io);
            return;
        };
        defer file.leave(io);
        file.lock.lockUncancelable(io);
        defer file.lock.unlock(io);

        if (self.removeSession() == .others_left) return;
        file.storage = null;
        self.destroy(io);
    }

    fn openMemory(io: Io, gpa: Allocator, path: []const u8, options: Options) !*Storage {
        const self = try gpa.create(Storage);
        errdefer gpa.destroy(self);
        self.* = .init(io, gpa, null, try gpa.dupe(u8, path), options);
        errdefer gpa.free(self.path);
        try self.store.open_memory(gpa, storeOptions(options));
        errdefer self.store.close(io);
        try self.createDatabase(io);
        return self;
    }

    fn openFile(io: Io, gpa: Allocator, path: []const u8, options: Options) !*Storage {
        const directory = std.fs.path.dirname(path) orelse ".";
        // Without `iterate`, some systems give a handle that cannot be synced.
        const dir = try Io.Dir.cwd().openDir(io, directory, .{ .iterate = true });
        errdefer dir.close(io);
        const self = try gpa.create(Storage);
        errdefer gpa.destroy(self);
        self.* = .init(io, gpa, dir, try gpa.dupe(u8, path), options);
        errdefer gpa.free(self.path);
        const name = std.fs.path.basename(self.path);
        self.store.open(io, gpa, dir, name, storeOptions(options)) catch |err| {
            return if (err == error.WouldBlock) error.FileLocked else err;
        };
        errdefer self.store.close(io);
        const note = try self.readNote(io);
        const is_noted = !std.mem.allEqual(u8, &note, 0);
        if (is_noted and !options.is_of_group) return error.DataOfGroup;
        try self.readInfo(io);
        return self;
    }

    fn init(io: Io, gpa: Allocator, dir: ?Io.Dir, path: []const u8, options: Options) Storage {
        return .{
            .gpa = gpa,
            .store = undefined,
            .dir = dir,
            .path = path,
            .is_exclusive = options.is_exclusive,
            .next_transaction = 0,
            .usage = .init(io),
        };
    }

    fn storeOptions(options: Options) strata.store.Options {
        const cache_pages = @max(options.cache_pages, 16);
        const write_back_bytes = @as(u64, options.write_back_pages) * options.page_size;
        return .{
            .page_size = options.page_size,
            .page_count_max = std.math.maxInt(u32),
            .cache_pages_max = cache_pages,
            .transaction_pages_max = cache_pages,
            .sync_policy = syncPolicy(&options),
            .is_commit_synced = !options.is_of_group,
            .write_back_bytes = write_back_bytes,
            .write_back_by = if (options.is_of_group) .caller else .committer,
            .log_segment_bytes_max = write_back_bytes,
        };
    }

    fn syncPolicy(options: *const Options) SyncPolicy {
        if (!options.is_durable) return .none;
        return if (options.waits_for_drive) .full_fsync else .fsync;
    }

    /// How a copy of the database waits for the disk, which it does in any case.
    pub fn copyPolicy(self: *const Storage) SyncPolicy {
        return if (self.waitsForDrive()) .full_fsync else .fsync;
    }

    pub fn waitsForDrive(self: *const Storage) bool {
        return self.store.options.sync_policy == .full_fsync;
    }

    /// How many pages may be in memory for reading. One in memory has all of its pages there.
    pub fn cachePages(self: *const Storage) u32 {
        return self.store.options.cache_pages_max;
    }

    fn destroy(self: *Storage, io: Io) void {
        const gpa = self.gpa;
        self.statistics.deinit(gpa);
        self.usage.deinit(gpa);
        if (self.follower) |follower| follower.vtable.finish(follower.context);
        const lsn = self.store.close_lsn(io);
        if (self.follower) |follower| follower.vtable.close(follower.context, lsn);
        if (self.dir) |dir| dir.close(io);
        gpa.free(self.path);
        gpa.destroy(self);
    }

    fn readInfo(self: *Storage, io: Io) !void {
        var pages: Pages = .ofStore(self.gpa, io, &self.store);
        defer pages.deinit();
        if (pages.pageCount() <= pages_mod.info_page_id) return self.createDatabase(io);
        self.next_transaction = (try readFileInfo(&pages)).next_transaction;
    }

    pub fn readFileInfo(pages: *Pages) !FileInfo {
        const page = try pages.view(pages_mod.info_page_id);
        defer pages.release(page);
        return FileInfo.read(page.data);
    }

    /// Whether nothing was ever done in the database, so that any other new one with this page size
    /// is the same.
    pub fn isNew(self: *Storage, io: Io) !bool {
        var pages: Pages = .ofStore(self.gpa, io, &self.store);
        defer pages.deinit();
        const info = try readFileInfo(&pages);
        const is_empty = pages.pageCount() == pages_mod.schema_root_id + 1;
        return is_empty and info.next_transaction == first_transaction_id;
    }

    /// Where the database is in the log of a group (`src/server/group.zig`), or zeros.
    pub fn readNote(self: *Storage, io: Io) !strata.store.Note {
        var snapshot = try self.store.begin_read(io);
        defer snapshot.end(io);
        return snapshot.note(io);
    }

    /// Makes a database without any tables out of an empty store, in one commit.
    fn createDatabase(self: *Storage, io: Io) !void {
        var pages: Pages = .ofStore(self.gpa, io, &self.store);
        defer pages.deinit();
        try pages.begin(.none);
        {
            errdefer pages.rollback();
            const info: FileInfo = .{
                .next_transaction = first_transaction_id,
                .folds_names = true,
            };
            const page = try pages.create();
            defer pages.releaseEdit(page);
            assert(page.id == pages_mod.info_page_id);
            info.write(page.data);
            const root = try pages.create();
            defer pages.releaseEdit(root);
            assert(root.id == pages_mod.schema_root_id);
            btree.initLeafPage(root.data, pages.page_size, root.id);
        }
        try pages.commit();
        self.next_transaction = first_transaction_id;
    }

    /// The database is one on its own from now on. The others of the group go on without it.
    pub fn leaveGroup(self: *Storage, io: Io) !void {
        assert(self.quorum == null);
        var pages: Pages = .ofStore(self.gpa, io, &self.store);
        defer pages.deinit();
        try pages.begin(.none);
        errdefer if (pages.is_writing) pages.rollback();
        var info = try readFileInfo(&pages);
        if (info.servers_page != 0) try pages.free(info.servers_page);
        info.servers_page = 0;
        {
            const page = try pages.edit(pages_mod.info_page_id);
            defer pages.releaseEdit(page);
            info.write(page.data);
        }
        pages.transaction.note_set(@splat(0));
        try pages.commit();
        try self.store.sync(io);
    }

    pub const Facts = struct {
        page_size: u32,
        page_count: u32,
        free_page_count: u32,
        /// Without what is only in the log. 0 for a database in memory.
        file_size: u64,
        /// That of the version that has changed something last.
        format_version: u32,
    };

    pub fn facts(self: *Storage, io: Io) !Facts {
        var pages: Pages = .ofStore(self.gpa, io, &self.store);
        defer pages.deinit();
        const info = try readFileInfo(&pages);
        var snapshot = try self.store.begin_read(io);
        defer snapshot.end(io);
        const counts = try snapshot.counts(io);
        const file_size = if (self.dir) |dir|
            (try dir.statFile(io, std.fs.path.basename(self.path), .{})).size
        else
            0;
        return .{
            .page_size = self.store.page_size,
            .page_count = counts.pages,
            .free_page_count = counts.free,
            .file_size = file_size,
            .format_version = info.version,
        };
    }

    // ── Transaction IDs ───────────────

    /// An ID for the transaction that `pages` has just begun. No row in the database has it.
    pub fn takeTransactionId(self: *Storage, pages: *Pages) !u64 {
        assert(pages.is_writing);
        var info = try readFileInfo(pages);
        if (pages.quorum != null and pages.quorum_token != self.quorum_token) {
            // Another server may have led since, and has taken some of those that were reserved.
            self.next_transaction = @max(self.next_transaction, info.next_transaction);
            self.quorum_token = pages.quorum_token;
        }
        const id = self.next_transaction;
        const is_older = info.version < file_info.format_version;
        if (id >= info.next_transaction or is_older) {
            const page = try pages.edit(pages_mod.info_page_id);
            defer pages.releaseEdit(page);
            // More than one if the transactions that reserved them were rolled back.
            info.next_transaction = @max(info.next_transaction, id + transaction_id_block);
            info.write(page.data);
        }
        self.next_transaction = id + 1;
        return id;
    }
};

/// 0 stands for no transaction, and 1 for one that is long over.
const first_transaction_id = 2;

// ── Open files ───────────────

/// A file that sessions of this process have open, or are about to open or close.
const OpenFile = struct {
    /// See `realPath`.
    path: []const u8,
    /// Sessions, and callers of `open` and `close`. `registry_lock` guards it.
    user_count: u32,
    /// Held while the file is opened or closed. That can take long, and other files do not wait
    /// for it. Guards what follows.
    lock: Io.Mutex,
    storage: ?*Storage,

    /// Finds or makes the one for `path`. Every caller has to `leave` it.
    fn enter(io: Io, gpa: Allocator, path: []const u8) !*OpenFile {
        const real_path = try realPath(io, gpa, path);
        defer gpa.free(real_path);
        registry_lock.lockUncancelable(io);
        defer registry_lock.unlock(io);

        for (registry.items) |file| {
            if (!std.mem.eql(u8, file.path, real_path)) continue;
            file.user_count += 1;
            return file;
        }
        const file = try registry_allocator.create(OpenFile);
        errdefer registry_allocator.destroy(file);
        file.* = .{
            .path = try registry_allocator.dupe(u8, real_path),
            .user_count = 1,
            .lock = .init,
            .storage = null,
        };
        errdefer registry_allocator.free(file.path);
        try registry.append(registry_allocator, file);
        return file;
    }

    /// The caller is one already.
    fn addUser(self: *OpenFile, io: Io) void {
        registry_lock.lockUncancelable(io);
        defer registry_lock.unlock(io);
        assert(self.user_count >= 1);
        self.user_count += 1;
    }

    fn leave(self: *OpenFile, io: Io) void {
        registry_lock.lockUncancelable(io);
        defer registry_lock.unlock(io);

        self.user_count -= 1;
        if (self.user_count > 0) return;
        assert(self.storage == null);
        const place = std.mem.findScalar(*OpenFile, registry.items, self).?;
        _ = registry.swapRemove(place);
        registry_allocator.free(self.path);
        registry_allocator.destroy(self);
    }
};

/// Not in the allocator of a caller, because it lives on when the first one has closed its
/// database.
var registry: std.ArrayList(*OpenFile) = .empty;
var registry_lock: Io.Mutex = .init;
const registry_allocator = std.heap.smp_allocator;

/// The one name that the file has for all who use it. The log is next to it: opened through a
/// symbolic link, or after the working directory has changed, a database has to find the same one.
/// The caller frees the name.
pub fn realPath(io: Io, gpa: Allocator, path: []const u8) ![]const u8 {
    const cwd = Io.Dir.cwd();
    var buffer: [Io.Dir.max_path_bytes]u8 = undefined;
    if (try isMissing(io, path)) {
        const directory = std.fs.path.dirname(path) orelse ".";
        const length = cwd.realPathFile(io, directory, &buffer) catch |err|
            return givenPath(gpa, path, err);
        return std.fs.path.join(gpa, &.{ buffer[0..length], std.fs.path.basename(path) });
    }
    const length = cwd.realPathFile(io, path, &buffer) catch |err|
        return givenPath(gpa, path, err);
    return gpa.dupe(u8, buffer[0..length]);
}

/// Not every system can tell the real path. The name is good as long as nobody uses another one.
fn givenPath(gpa: Allocator, path: []const u8, err: anyerror) ![]const u8 {
    if (err == error.FileNotFound) return error.FileNotFound;
    log.debug("no real path for {s}: {t}", .{ path, err });
    return gpa.dupe(u8, path);
}

/// Whether a database can be created with this name. A link to a file that is not there gets an
/// empty one, since only that has a real path.
fn isMissing(io: Io, path: []const u8) !bool {
    const cwd = Io.Dir.cwd();
    if (cwd.openFile(io, path, .{ .mode = .read_write })) |file| {
        file.close(io);
        return false;
    } else |err| if (err != error.FileNotFound) return err;
    const is_name = path.len > 0 and !std.fs.path.isSep(path[path.len - 1]);
    if (is_name) _ = cwd.statFile(io, path, .{ .follow_symlinks = false }) catch return true;
    const file = try cwd.createFile(io, path, .{ .read = true, .truncate = false });
    file.close(io);
    return false;
}

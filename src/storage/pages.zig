//! Pages: how a session reads, changes, adds and frees the pages of a database, and how it commits
//! that or takes it back.
//!
//! The pages are in a store of strata: readers see one commit from beginning to end and never wait,
//! and one transaction at a time changes pages. A session is one user of the store, with at most
//! one transaction. `source` says where it reads from now. While no statement is running, that is
//! the transaction, if there is one, or else the last commit.
//!
//! The two ways to hold a page have a type each, so that a change of a page that was only asked for
//! to read does not compile:
//!   - `PageView` is for reading. Its bytes stay as they are until `release`, whoever changes the
//!     page meanwhile through another `PageEdit` or not. So after `edit` of the same page, a view
//!     may have the old contents.
//!   - `PageEdit` is for changing the page. Whatever is in it at `releaseEdit` is the new content.
//!     Taking one costs a copy of the page and a place in the log, so a path to a leaf is read with
//!     views, and only what really changes is taken with `edit` or `editView`.
//!
//! Every page that is held has to be released, after an error too, and before `source` changes.

const std = @import("std");
const strata = @import("strata");
const buffer_pool_mod = @import("buffer_pool.zig");
const page_mod = @import("page.zig");
const quorum_mod = @import("quorum.zig");
const SchemaClock = @import("schema_clock.zig").SchemaClock;

const Allocator = std.mem.Allocator;
const BufferPool = buffer_pool_mod.BufferPool;
const Io = std.Io;
const PageHeader = page_mod.PageHeader;
const Quorum = quorum_mod.Quorum;
const Store = strata.store.Store;
const Transaction = strata.store.Transaction;
const assert = std.debug.assert;

/// The page with what the database says about itself, see `file_info.zig`.
pub const info_page_id: u32 = strata.store.page_id_first;
/// The root of the tree with the schema.
pub const schema_root_id: u32 = info_page_id + 1;

/// The bytes of a page that belong to strata come first.
const own_offset = strata.store.page_header_size;
/// strata wants a type for each page. Silica has types of its own, in the bytes that are its own.
const strata_page_type = strata.store.page_type_min;

/// A page that is held for reading.
pub const PageView = struct {
    id: u32,
    data: []const u8,
    /// Where the page is held; for `Pages.release`.
    slot: u32 = 0,

    pub fn header(self: PageView) !PageHeader {
        return PageHeader.deserialize(self.data[0..page_mod.PAGE_HEADER_SIZE]);
    }
};

/// A page that is held for changing it.
pub const PageEdit = struct {
    id: u32,
    data: []u8,

    pub fn header(self: PageEdit) !PageHeader {
        return self.view().header();
    }

    pub fn setHeader(self: PageEdit, new: PageHeader) void {
        assert(new.page_id == self.id);
        new.serialize(self.data[0..page_mod.PAGE_HEADER_SIZE]);
    }

    /// The same page for a function that only reads it. Must not be released.
    pub fn view(self: PageEdit) PageView {
        return .{ .id = self.id, .data = self.data };
    }
};

/// One commit, for all who go on reading it.
pub const Lease = struct {
    snapshot: strata.store.Snapshot,
    page_count: u32,
    users: u32,
    /// Whether no server had anything newer when it was taken.
    is_newest: bool = false,
    /// By the clock of the schema. Null if a commit was on its way then that changes the schema.
    schema_time: ?u64 = null,
};

/// Names what the definitions of the tables are now. What was read of them with one version holds
/// as long as the version is the same.
pub const SchemaVersion = union(enum) {
    /// By the clock that all sessions share.
    time: u64,
    /// This commit has it.
    commit: u64,
    /// So often has a transaction changed it.
    change: struct { transaction: u64, count: u64 },
    /// Nobody can tell.
    unknown,

    pub fn isSame(a: SchemaVersion, b: SchemaVersion) bool {
        return a != .unknown and std.meta.eql(a, b);
    }
};

pub const Pages = struct {
    /// For what the caller builds while it changes pages.
    allocator: Allocator,
    io: Io,
    /// How many bytes of a page belong to the caller.
    page_size: u32,
    backing: Backing,
    /// Set if other servers have the same data.
    quorum: ?Quorum = null,
    /// Of the transaction, for `quorum`.
    quorum_token: u64 = 0,
    /// Whether what was read here came from the server that leads, or was said to. Then nothing
    /// older may follow, even if another server leads now.
    expects_newest: bool = false,
    source: Source = .idle,
    /// Valid while `is_writing`.
    transaction: Transaction = undefined,
    is_writing: bool = false,
    /// Whether the commit that the transaction builds on is known to be on the disk, or to count
    /// for the other servers.
    has_durable_base: bool = false,
    /// How many transactions there have been, to tell one from the next.
    transaction_count: u64 = 0,
    /// Grows whenever the catalog changes within a transaction, also when a change is taken back.
    schema_change_count: u64 = 0,
    /// The same without the numbers that sequences give, which stand in the catalog too.
    definition_change_count: u64 = 0,
    /// Set if other sessions can have the same database.
    schema_clock: ?*SchemaClock = null,
    /// Valid while `is_writing`: what `definition_change_count` was when the transaction began, and
    /// what the clock said.
    began_with: struct { count: u64, time: ?u64 } = .{ .count = 0, .time = null },
    /// Pages that were not there or could not be read or changed. Whoever runs a statement finds
    /// out here that somebody has ignored such an error.
    failure_count: u64 = 0,
    /// Another server leads since the transaction has begun, so it cannot be committed. Most of
    /// those who look at pages say of every error of them that the disk has failed.
    has_lost_lead: bool = false,
    /// What is read while no statement is running, and how many pages of it are held.
    idle_snapshot: strata.store.Snapshot = undefined,
    idle_count: u32 = 0,

    const Backing = union(enum) {
        store: *Store,
        /// A file of Silica 1, which is only read.
        old_file: *BufferPool,
    };

    pub const Source = union(enum) {
        /// No statement is running.
        idle,
        lease: *Lease,
        /// The transaction with this number.
        transaction: u64,
        past: Past,
    };

    /// A transaction as it was at one of its savepoints, while it goes on changing pages. A query
    /// reads this if it calls a function that changes the tables. Nothing can be changed here.
    pub const Past = struct { transaction: u64, savepoint: u32 };

    pub fn ofStore(allocator: Allocator, io: Io, store: *Store) Pages {
        return .{
            .allocator = allocator,
            .io = io,
            .page_size = store.page_size - own_offset,
            .backing = .{ .store = store },
        };
    }

    pub fn ofOldFile(pool: *BufferPool) Pages {
        return .{
            .allocator = pool.allocator,
            .io = pool.pager.io,
            .page_size = pool.pager.page_size,
            .backing = .{ .old_file = pool },
        };
    }

    /// How many bytes a page takes in the file.
    pub fn filePageSize(self: *const Pages) u32 {
        return switch (self.backing) {
            .store => self.page_size + own_offset,
            .old_file => self.page_size,
        };
    }

    /// The transaction is gone, and nobody holds a page.
    pub fn deinit(self: *Pages) void {
        assert(!self.is_writing);
        assert(self.idle_count == 0);
        self.* = undefined;
    }

    /// The root of the tree with the schema.
    pub fn schemaRoot(self: *const Pages) u32 {
        return switch (self.backing) {
            .store => schema_root_id,
            .old_file => page_mod.SCHEMA_ROOT_PAGE_ID,
        };
    }

    /// How many pages there are. No page has an ID as high as this.
    pub fn pageCount(self: *Pages) u32 {
        const store = switch (self.backing) {
            .old_file => |pool| return pool.pager.page_count,
            .store => |store| store,
        };
        if (self.readsTransaction()) return self.transaction.meta.page_count;
        if (self.source == .lease) return self.source.lease.page_count;
        // Too many are as good as the right number: it is there to notice a ring.
        const snapshot = store.begin_read(self.io) catch return std.math.maxInt(u32);
        const lease = self.newLease(snapshot) catch return std.math.maxInt(u32);
        defer self.releaseLease(lease);
        return lease.page_count;
    }

    // ── Reading ───────────────

    pub fn view(self: *Pages, id: u32) !PageView {
        errdefer self.failure_count += 1;
        const store = switch (self.backing) {
            .old_file => |pool| return .{ .id = id, .data = (try pool.fetchPage(id)).data },
            .store => |store| store,
        };
        const page = if (self.readsTransaction()) page: {
            try self.checkLeading();
            break :page switch (self.source) {
                .past => |past| try self.transaction.read_at(self.io, id, past.savepoint),
                else => try self.transaction.read(self.io, id),
            };
        } else switch (self.source) {
            .lease => |lease| try lease.snapshot.read(self.io, id),
            .transaction, .past => return error.TransactionEnded,
            .idle => page: {
                if (self.idle_count == 0) self.idle_snapshot = try store.begin_read(self.io);
                errdefer if (self.idle_count == 0) self.idle_snapshot.end(self.io);
                const page = try self.idle_snapshot.read(self.io, id);
                self.idle_count += 1;
                break :page page;
            },
        };
        return .{ .id = id, .data = page.bytes[own_offset..], .slot = page.slot };
    }

    pub fn release(self: *Pages, page: PageView) void {
        if (self.backing == .old_file) return self.backing.old_file.unpinPage(page.id, false);
        const bytes = (page.data.ptr - own_offset)[0 .. page.data.len + own_offset];
        const held: strata.store.View = .{ .id = page.id, .bytes = bytes, .slot = page.slot };
        if (self.readsTransaction()) return self.transaction.release(self.io, held);
        switch (self.source) {
            .lease => |lease| lease.snapshot.release(self.io, held),
            .transaction, .past => unreachable, // `view` gave none.
            .idle => {
                self.idle_snapshot.release(self.io, held);
                self.idle_count -= 1;
                if (self.idle_count == 0) self.idle_snapshot.end(self.io);
            },
        }
    }

    /// Whether a transaction was read that is over.
    pub fn hasEnded(self: *const Pages, source: Source) bool {
        return switch (source) {
            .idle, .lease => false,
            .transaction => |number| !self.isCurrent(number),
            .past => |past| !self.isCurrent(past.transaction),
        };
    }

    fn isCurrent(self: *const Pages, transaction: u64) bool {
        return self.is_writing and transaction == self.transaction_count;
    }

    fn readsTransaction(self: *const Pages) bool {
        return self.is_writing and switch (self.source) {
            .idle => true,
            .lease => false,
            .transaction => |number| self.isCurrent(number),
            .past => |past| self.isCurrent(past.transaction),
        };
    }

    /// The last commit that is durable, to be released by the caller.
    pub fn newestLease(self: *Pages) !*Lease {
        assert(!self.is_writing);
        try self.awaitNewest();
        const time = self.schemaTime();
        return self.keep(try self.backing.store.begin_read(self.io), time);
    }

    /// The commit that a transaction would build on now, once it is durable, or counts for the
    /// other servers. For a session that may write later, and only if all that it has read by
    /// then still holds.
    pub fn leaseToBuildOn(self: *Pages) !*Lease {
        assert(!self.is_writing);
        try self.awaitNewest();
        const time = self.schemaTime();
        const snapshot = self.backing.store.begin_read_last(self.io) catch |err| {
            // As in `awaitBase`.
            return if (self.quorum != null and err == error.Failed) error.NotLeader else err;
        };
        return self.keep(snapshot, time);
    }

    /// Owns the snapshot, also after an error. `time` is `schemaTime` before it was taken.
    fn keep(self: *Pages, snapshot: strata.store.Snapshot, time: ?u64) !*Lease {
        const lease = try self.newLease(snapshot);
        lease.is_newest = self.quorum == null or self.expects_newest;
        if (time != null and time == self.schemaTime()) lease.schema_time = time;
        return lease;
    }

    fn schemaTime(self: *const Pages) ?u64 {
        return if (self.schema_clock) |clock| clock.now() else null;
    }

    pub fn schemaVersion(self: *const Pages) SchemaVersion {
        switch (self.source) {
            .lease => |lease| {
                if (lease.schema_time) |time| return .{ .time = time };
                return .{ .commit = lease.snapshot.lsn };
            },
            .idle, .transaction => {
                if (!self.readsTransaction()) return .unknown;
                const count = self.definition_change_count;
                const has_changed = count != self.began_with.count;
                if (!has_changed) if (self.began_with.time) |time| return .{ .time = time };
                return .{ .change = .{ .transaction = self.transaction_count, .count = count } };
            },
            .past => return .unknown,
        }
    }

    /// Whether what is read now was the newest when the statement began. Its rows can come long
    /// after that, when this server has begun to lead.
    pub fn readsNewest(self: *const Pages) bool {
        if (self.quorum == null) return true;
        return switch (self.source) {
            .lease => |lease| lease.is_newest,
            .idle, .transaction, .past => self.expects_newest,
        };
    }

    /// A server that does not lead lets others read too, and is a little behind.
    fn awaitNewest(self: *Pages) !void {
        const quorum = self.quorum orelse return;
        if (quorum.leads()) self.expects_newest = true;
        if (self.expects_newest) try quorum.awaitNewest();
    }

    /// Owns the snapshot, also after an error.
    fn newLease(self: *Pages, snapshot: strata.store.Snapshot) !*Lease {
        var held = snapshot;
        errdefer held.end(self.io);
        const lease = try self.allocator.create(Lease);
        errdefer self.allocator.destroy(lease);
        const page_count = (try held.counts(self.io)).pages;
        lease.* = .{ .snapshot = held, .page_count = page_count, .users = 1 };
        return lease;
    }

    pub fn shareLease(self: *Pages, lease: *Lease) *Lease {
        assert(self.backing == .store);
        assert(lease.users > 0);
        lease.users += 1;
        return lease;
    }

    pub fn releaseLease(self: *Pages, lease: *Lease) void {
        assert(lease.users > 0);
        lease.users -= 1;
        if (lease.users > 0) return;
        lease.snapshot.end(self.io);
        self.allocator.destroy(lease);
    }

    // ── Changing ───────────────

    pub fn edit(self: *Pages, id: u32) !PageEdit {
        errdefer self.failure_count += 1;
        try self.checkWriting();
        if (id < info_page_id) return error.PageCorrupt;
        return ownPart(try self.transaction.write(self.io, id));
    }

    pub fn releaseEdit(self: *Pages, page: PageEdit) void {
        assert(self.is_writing);
        const bytes = (page.data.ptr - own_offset)[0 .. page.data.len + own_offset];
        self.transaction.release_edit(.{ .id = page.id, .bytes = bytes });
    }

    /// Hold a page for changing it that was held for reading. Gives `page` back, after an error
    /// too: what the caller has read from it must not be used any more.
    pub fn editView(self: *Pages, page: PageView) !PageEdit {
        defer self.release(page);
        return self.edit(page.id);
    }

    fn ownPart(page: strata.store.Edit) PageEdit {
        return .{ .id = page.id, .data = page.bytes[own_offset..] };
    }

    fn checkWriting(self: *Pages) !void {
        if (self.backing == .old_file or !self.is_writing) return error.NoTransaction;
        if (self.source == .lease or self.source == .past) return error.NoTransaction;
        try self.checkLeading();
    }

    /// Otherwise the transaction cannot be committed any more, and what the new leader has changed
    /// waits for its end.
    fn checkLeading(self: *Pages) !void {
        const quorum = self.quorum orelse return;
        if (quorum.leads()) return;
        self.has_lost_lead = true;
        return error.NotLeader;
    }

    // ── Adding and freeing ───────────────

    /// A page that nobody uses, all zero, held for changing it.
    pub fn create(self: *Pages) !PageEdit {
        errdefer self.failure_count += 1;
        try self.checkWriting();
        return ownPart(try self.transaction.create(self.io, strata_page_type));
    }

    /// Nobody uses page `id` any more, and nobody holds it.
    pub fn free(self: *Pages, id: u32) !void {
        errdefer self.failure_count += 1;
        try self.checkWriting();
        // Only a damaged tree has such a page.
        if (id <= schema_root_id or id >= self.pageCount()) return error.PageCorrupt;
        try self.transaction.free(self.io, id);
    }

    // ── Transactions ───────────────

    /// Begins a transaction on top of the last commit. Only one session has one at a time: waits
    /// for it up to `timeout`, then `Timeout`.
    pub fn begin(self: *Pages, timeout: Io.Timeout) !void {
        assert(!self.is_writing);
        try self.checkLeading();
        self.has_lost_lead = false;
        while (true) {
            try self.backing.store.begin_write(&self.transaction, self.io, timeout);
            errdefer self.transaction.rollback(self.io);
            const quorum = self.quorum orelse break;
            self.quorum_token = try quorum.begin();
            self.expects_newest = true;
            if (!self.transaction.has_lost_base(self.io)) break;
            // Others have led in between, and what this would be built on did not come to be.
            self.transaction.rollback(self.io);
        }
        self.is_writing = true;
        self.has_durable_base = false;
        self.transaction_count += 1;
        // Nobody else can begin to commit now. If one is on its way, this builds on it.
        self.began_with = .{ .count = self.definition_change_count, .time = self.schemaTime() };
    }

    /// Whoever writes begins on top of the last commit, though that may be on its way to the disk
    /// still, or to the other servers. A client must not be told of anything that a power cut or
    /// another leader can take back, so this waits for it. `commit` does it too.
    pub fn awaitBase(self: *Pages) !void {
        assert(self.is_writing);
        if (self.has_durable_base) return;
        self.transaction.await_base(self.io) catch |err| {
            if (self.quorum == null or err != error.Failed) return err;
            // Only a leader that is none any more takes a commit back.
            self.has_lost_lead = true;
            return error.NotLeader;
        };
        self.has_durable_base = true;
    }

    /// Whether the transaction begins where `lease` is, so that all that was read there still
    /// holds.
    pub fn isBasedOn(self: *const Pages, lease: *const Lease) bool {
        assert(self.is_writing);
        return self.transaction.base == lease.snapshot.lsn;
    }

    /// The changes are durable when this returns, and others can see them. After an error, none of
    /// them is left, and there is no transaction.
    pub fn commit(self: *Pages) !void {
        assert(self.is_writing);
        const has_changed = self.definition_change_count != self.began_with.count;
        const clock = if (has_changed) self.schema_clock else null;
        if (clock) |own| own.begin();
        defer if (clock) |own| own.end();
        if (self.quorum) |quorum| {
            self.is_writing = false;
            const outcome = try quorum.commit(&self.transaction, self.quorum_token);
            // It has read what was there when it began, and nobody else has looked at that.
            if (outcome == .unchanged) try self.awaitNewest();
            return;
        }
        self.transaction.commit(self.io) catch |err| {
            self.rollback();
            return err;
        };
        self.is_writing = false;
    }

    /// Takes all changes back. Cannot fail.
    pub fn rollback(self: *Pages) void {
        assert(self.is_writing);
        self.transaction.rollback(self.io);
        self.is_writing = false;
    }

    /// A point to go back to. Its number is one more than that of the one before.
    pub fn savepoint(self: *Pages) !u32 {
        assert(self.is_writing);
        return self.transaction.savepoint_begin();
    }

    /// Takes back what has changed since the savepoint, which stays. Later ones are gone. After an
    /// error only `rollback` is left.
    pub fn rollbackTo(self: *Pages, number: u32) !void {
        assert(self.is_writing);
        self.countSchemaChange();
        try self.transaction.savepoint_rollback(self.io, number);
    }

    pub fn countSchemaChange(self: *Pages) void {
        self.schema_change_count += 1;
        self.definition_change_count += 1;
    }

    /// Forgets the savepoint and later ones. The changes stay.
    pub fn releaseSavepoint(self: *Pages, number: u32) void {
        assert(self.is_writing);
        self.transaction.savepoint_release(number);
    }
};

/// The pages of a tree are all different ones. A page that two places lead to would be given back
/// twice. Changes the order of `ids`.
pub fn checkDistinct(ids: []u32) !void {
    if (ids.len == 0) return;
    std.mem.sort(u32, ids, {}, std.sort.asc(u32));
    for (ids[1..], ids[0 .. ids.len - 1]) |id, before| {
        if (id == before) return error.PageCorrupt;
    }
}

/// Pages in a temporary file, with a transaction that is always open. For tests only.
pub const TestPages = struct {
    tmp: std.testing.TmpDir,
    store: Store,
    pages: Pages,
    options: strata.store.Options,

    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const file_name = "test.db";

    /// In place, because the pages keep a pointer to the store. The pages that every database has
    /// are there, all zero.
    pub fn init(self: *TestPages, page_size: u32, capacity: u32) !void {
        self.options = .{
            .page_size = page_size,
            .page_count_max = 1 << 24,
            .cache_pages_max = @max(capacity, 16),
            .transaction_pages_max = @max(capacity, 16),
            .sync_policy = .none,
            .write_back_bytes = 1 << 20,
            .log_segment_bytes_max = 1 << 20,
        };
        self.tmp = std.testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        try self.open();
        errdefer self.close();
        for ([_]u32{ info_page_id, schema_root_id }) |id| {
            const page = try self.pages.create();
            defer self.pages.releaseEdit(page);
            assert(page.id == id);
        }
    }

    fn open(self: *TestPages) !void {
        try self.store.open(io, gpa, self.tmp.dir, file_name, self.options);
        errdefer self.store.close(io);
        self.pages = .ofStore(gpa, io, &self.store);
        try self.pages.begin(.none);
    }

    fn close(self: *TestPages) void {
        if (self.pages.is_writing) self.pages.rollback();
        self.pages.deinit();
        self.store.close(io);
    }

    /// Commit, and read everything again with nothing in memory.
    pub fn reopen(self: *TestPages) !void {
        try self.pages.commit();
        self.close();
        try self.open();
    }

    pub fn deinit(self: *TestPages) void {
        self.close();
        self.tmp.cleanup();
    }
};

// ── Tests ────────────────────────────

test "Pages: what is written into an edit is there for the next view" {
    var fixture: TestPages = undefined;
    try fixture.init(512, 8);
    defer fixture.deinit();
    const pages = &fixture.pages;

    const page_count = pages.pageCount();
    const id = new: {
        const page = try pages.create();
        defer pages.releaseEdit(page);
        for (page.data) |byte| try std.testing.expectEqual(0, byte);
        page.setHeader(.{ .page_type = .leaf, .page_id = page.id });
        page.data[100] = 1;
        break :new page.id;
    };
    try std.testing.expect(id >= page_count);
    try std.testing.expect(id < pages.pageCount());

    {
        const view = try pages.view(id);
        try std.testing.expectEqual(1, view.data[100]);
        const page = try pages.editView(view);
        defer pages.releaseEdit(page);
        page.data[100] += 1;
        try std.testing.expectEqual(2, page.view().data[100]);
    }
    try fixture.reopen();
    const view = try pages.view(id);
    defer pages.release(view);
    try std.testing.expectEqual(2, view.data[100]);
}

test "Pages: a page that was freed is the next one that is added, all zero" {
    var fixture: TestPages = undefined;
    try fixture.init(512, 8);
    defer fixture.deinit();
    const pages = &fixture.pages;

    var ids: [3]u32 = undefined;
    for (&ids) |*id| {
        const page = try pages.create();
        defer pages.releaseEdit(page);
        @memset(page.data, 0xEE);
        page.setHeader(.{ .page_type = .leaf, .page_id = page.id });
        id.* = page.id;
    }
    const page_count = pages.pageCount();
    try pages.free(ids[1]);
    const page = try pages.create();
    defer pages.releaseEdit(page);
    try std.testing.expectEqual(ids[1], page.id);
    for (page.data) |byte| try std.testing.expectEqual(0, byte);
    try std.testing.expectEqual(page_count, pages.pageCount());
}

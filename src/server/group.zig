//! A server that is one of a group: several servers, on a machine each, that have the same
//! database.
//!
//!     silica server --raft-id 1 \
//!         --raft-nodes 1=10.0.0.1:5433,2=10.0.0.2:5433,3=10.0.0.3:5433 app.db
//!
//! One of them leads and runs all statements that change something. What a transaction has changed,
//! page by page, goes into a log that the servers agree on, and the client is told of the commit
//! when most of them have it on their disks. All of them, the leader too, commit it to their own
//! database in the order of the log. If the leader goes, another one that has all commits takes its
//! place, after about `raft-timeout`. So as long as most of the servers are there, no commit is
//! lost that a client was told of. The agreement is synod's: see its `docs/adr/0014`.
//!
//! What a client reads from the leader is never old: before a statement looks at the database, the
//! leader asks the others whether it still leads. The other servers let clients read too, and are a
//! little behind, like a hot standby of PostgreSQL.
//!
//! The list of the servers is on a page of the database (`servers.zig`), so that all of them know
//! of a change at the same place in the log.
//!
//! How a commit goes, on the leader:
//!   1. The session has changed pages in a transaction of the store, and nobody else can begin one
//!      meanwhile. `commit` puts what has changed into the log, proposes the transaction to the
//!      store, and waits. The next session builds on it, but nobody can read it yet.
//!   2. When most servers have it, the host calls `apply`. There the store hears that the commit of
//!      the session counts. On other servers `apply` makes the same changes in a transaction of its
//!      own.
//! If another server comes to lead in between, and has something else at that place in the log, the
//! commit is taken back, and with it all that is built on it. The clients are told that they have
//! to repeat their transactions.
//!
//! What has changed too much for one record goes into the log in parts, and is committed with the
//! last one. Until then the servers keep the parts in files (`parts.zig`). Those that do not lead
//! also make the changes at once, in a transaction that stays open, so that nobody has to wait
//! long for them at the last part.
//!
//! Allocation: `raft-log-size` for the log, which is in memory too, and each commit once more while
//! it is on its way, or a part of it.

const std = @import("std");
const silica = @import("silica");
const strata = @import("strata");
const synod = @import("synod");
const synod_strata = @import("synod_strata");
const listener_mod = @import("listener.zig");
const parts_mod = @import("parts.zig");
const servers_mod = @import("servers.zig");

const Allocator = std.mem.Allocator;
const Application = synod.host.Application;
const Host = synod.host.Host;
const Io = std.Io;
const Leadership = synod.host.Leadership;
const Node = synod.group.Node;
const Nodes = synod.group.Nodes;
const Part = parts_mod.Head;
const Pages = silica.pages.Pages;
const Parts = parts_mod.Parts;
const Position = synod.host.Position;
const quorum_mod = silica.quorum;
const Quorum = quorum_mod.Quorum;
const StateMachine = synod.interfaces.StateMachine;
const Storage = silica.storage.Storage;
const Term = synod.types.Term;
const Transaction = strata.store.Transaction;
const Uncancelable = silica.uncancelable.Uncancelable;
const assert = std.debug.assert;
const log = std.log.scoped(.group);
const nodes_max = synod.group.nodes_max;

pub const Options = struct {
    id: u32,
    /// All servers of the group, this one too. It counts only when this server starts for the first
    /// time: later the group knows better.
    nodes: Nodes,
    /// The same for all servers of the group, and another for every other group that they could
    /// reach. A server takes nothing from another group.
    name: []const u8 = "silica",
    /// How long nobody has to hear the leader before another one takes its place.
    timeout_ms: u32 = 1000,
    log_bytes_max: u32 = 128 << 20,
    /// Where the log is, and who this server is.
    directory: []const u8,
    /// Where to listen for the others.
    host: []const u8,
    /// Without it a power failure can take what the server has promised. For tests.
    has_sync: bool = true,

    pub const log_bytes_min = 16 << 20;

    /// The log has to hold several. A transaction that has changed more goes there in parts.
    pub fn recordLenMax(self: *const Options) u32 {
        return self.log_bytes_max / 8 - gather_len_max - 2 * limits.entry_bytes_max;
    }
};

/// How much may wait for the disk before commits wait too.
const gather_len_max = 512 * 1024;

const limits: synod.types.Message.Limits = .{
    .entries_max = 16,
    .entry_bytes_max = 128 * 1024,
    .snapshot_bytes_max = synod.host.snapshot_bytes,
};

/// So that the others go on hearing the leader while they take one.
const part_len_max = 4 << 20;

/// What a transaction has changed waits in memory for the others. If it is this many pages, it goes
/// to the disk first, and that has to wait for the commits before it.
const pages_waiting_max = 128;

const entries_max = 1 << 17;
const ticks_per_timeout = 20;

/// The connections of the server.
pub const Clients = struct {
    context: *anyopaque,
    dropFn: *const fn (*anyopaque, How) void,
    /// Set when the server has to end.
    ended: *Io.Event,

    pub const How = enum {
        /// They still get the answer to what they have sent.
        after_answer,
        now,
    };

    fn drop(self: Clients, how: How) void {
        self.dropFn(self.context, how);
    }
};

pub const OpenError = error{
    /// The database has something in it that the others do not have.
    DataOfOneServer,
    /// The log is of the time before the database left the group, or of another database. It would
    /// take back what was changed since.
    DataLeftGroup,
    /// The pages are too small for the list of the servers.
    PagesTooSmall,
};

pub const Group = struct {
    gpa: Allocator,
    io: Io,
    storage: *Storage,
    clients: Clients,
    options: Options,
    directories: Directories,
    log: synod_strata.DiskLog,
    transport: synod.tcp.Transport,
    host: Host,
    /// What the servers were when this one started for the first time.
    nodes_first: Nodes,
    listener: Io.net.Server = undefined,
    tasks: Io.Group = .init,
    /// The log or the database has failed, so the server has to end.
    failure: std.atomic.Value(bool) = .init(false),
    /// Set by a commit after which `writeBack` has something to do.
    log_is_long: Io.Event = .unset,

    /// Held during `sync`, which the host and `tidyUp` call.
    syncing: Io.Mutex = .init,
    /// Of everything below. Never held while anybody waits, for the store or for another server.
    mutex: Io.Mutex = .init,
    servers: synod.group.Group,
    /// What the page with the list of the servers had when `servers` was told of it last.
    servers_seen: servers_mod.Text = .empty,
    /// Whether this server leads, in `term`, and the sessions may change something.
    is_leading: std.atomic.Value(bool) = .init(false),
    term: Term = .zero,
    /// Another server has led after this term, or in it.
    term_over: Term = .zero,
    /// The commits that are on their way, all in `term`, the oldest first. Each is built on the one
    /// before it, and is proposed to the store.
    pending: std.Deque(*Pending) = .empty,
    /// The last commit in the database.
    committed: Position,
    /// When that came into it, in microseconds since 1970. 0 if it was there at the start.
    applied_at: std.atomic.Value(i64) = .init(0),
    /// The last record of the log that this server has, `committed` or a part after it.
    has: Position,
    parts: Parts,
    /// The transaction in which this server does what another one has done. It stays open from the
    /// first part of a commit to the last one.
    follower: Transaction = undefined, // SAFETY: only used if `is_following`
    is_following: bool = false,

    const Directories = struct {
        own: Io.Dir,
        log: Io.Dir,
        snapshots: Io.Dir,
        parts: Io.Dir,

        fn open(io: Io, path: []const u8) !Directories {
            const options: Io.Dir.CreateDirPathOpenOptions = .{
                .open_options = .{ .iterate = true },
            };
            const own = try Io.Dir.cwd().createDirPathOpen(io, path, options);
            errdefer own.close(io);
            // If a power failure took its name away, the server would come back without all that it
            // has agreed to.
            try silica.directory.syncParentOf(io, path);
            const log_dir = try own.createDirPathOpen(io, "log", options);
            errdefer log_dir.close(io);
            const snapshots = try own.createDirPathOpen(io, "snapshots", options);
            errdefer snapshots.close(io);
            const parts = try own.createDirPathOpen(io, "parts", options);
            errdefer parts.close(io);
            try silica.directory.sync(io, own);
            return .{ .own = own, .log = log_dir, .snapshots = snapshots, .parts = parts };
        }

        fn close(self: *const Directories, io: Io) void {
            self.parts.close(io);
            self.snapshots.close(io);
            self.log.close(io);
            self.own.close(io);
        }
    };

    /// A session waits for this in `commit`.
    const Pending = struct {
        /// The session ends it when there is an outcome.
        transaction: *Transaction,
        position: Position,
        outcome: ?Outcome = null,
        event: Io.Event = .unset,

        const Outcome = enum { committed, lost, unknown, failed };
    };

    /// Opens the log, and brings the database to where the log says it is. No session is open yet
    /// that uses the storage. `clients` can be called from now on.
    pub fn open(
        gpa: Allocator,
        io: Io,
        storage: *Storage,
        options: *const Options,
        clients: Clients,
    ) !*Group {
        assert(options.nodes.find(options.id) != null);
        assert(options.log_bytes_max >= Options.log_bytes_min);
        if (storage.store.page_size < servers_mod.page_size_min) return error.PagesTooSmall;
        const self = try gpa.create(Group);
        errdefer gpa.destroy(self);
        const directories: Directories = try .open(io, options.directory);
        errdefer directories.close(io);
        const nodes_first = try firstNodes(gpa, io, storage, options, directories.own);
        const committed = try readPosition(io, storage);
        self.* = .{
            .gpa = gpa,
            .io = io,
            .storage = storage,
            .clients = clients,
            .options = options.*,
            .directories = directories,
            .log = undefined,
            .transport = undefined,
            .host = undefined,
            .nodes_first = nodes_first,
            .servers = undefined,
            .committed = committed,
            .has = committed,
            .parts = undefined,
        };
        errdefer self.nodes_first.deinit(gpa);
        self.parts = try .open(gpa, io, directories.parts, options.has_sync, committed);
        errdefer self.parts.close();
        self.has = self.parts.position() orelse committed;
        self.options.nodes = try options.nodes.clone(gpa);
        errdefer self.options.nodes.deinit(gpa);
        try self.openLog();
        errdefer self.log.close(gpa);
        try self.openTransport();
        errdefer self.transport.deinit(gpa);
        try self.openHost();
        storage.quorum = self.quorum();
        return self;
    }

    /// The list with which this server has started for the first time. If that is now, the database
    /// has to be one that the others have too.
    fn firstNodes(
        gpa: Allocator,
        io: Io,
        storage: *Storage,
        options: *const Options,
        dir: Io.Dir,
    ) !Nodes {
        const is_alone = options.nodes.len == 1;
        const has_started = if (dir.access(io, "server", .{})) |_| true else |err| switch (err) {
            error.FileNotFound => false,
            else => return err,
        };
        if (try isOfOneServer(io, storage)) {
            if (has_started) return error.DataLeftGroup;
            if (!is_alone) return error.DataOfOneServer;
        }
        return synod.group.first_nodes(gpa, io, dir, options.id, &options.nodes);
    }

    /// Whether somebody has changed the database without a group.
    fn isOfOneServer(io: Io, storage: *Storage) !bool {
        const position = try readPosition(io, storage);
        return position.order(.zero) == .eq and !try storage.isNew(io);
    }

    fn openLog(self: *Group) !void {
        const log_bytes_max = self.options.log_bytes_max;
        try self.log.open(self.io, self.gpa, self.directories.log, .{
            .limits = .{
                .entries_max = entries_max,
                .data_bytes_max = log_bytes_max,
                .snapshot_bytes_max = limits.snapshot_bytes_max,
            },
            .sync_policy = if (self.options.has_sync) .full_fsync else .none,
            .segment_bytes_max = @max(log_bytes_max / 4, 4 << 20),
        });
    }

    fn openTransport(self: *Group) !void {
        const options = &self.options;
        try self.transport.init(self.io, self.gpa, &.{
            .cluster = std.hash.XxHash64.hash(0, options.name),
            .self = synod.group.node_id(options.id),
            .limits = limits,
            // This server need not be one of them.
            .peers_max = nodes_max,
            .retry_ms_max = @max(50, options.timeout_ms / 4),
            .ping_ms = options.timeout_ms,
            .silence_ms = options.timeout_ms * 5,
        });
    }

    fn openHost(self: *Group) !void {
        const gpa = self.gpa;
        const own = self.options.nodes.find(self.options.id).?;
        try self.servers.init(gpa, &self.host, &self.transport, &self.nodes_first, own);
        errdefer self.servers.deinit();
        const deps: synod.host.Deps = .{
            .store = self.log.store(),
            .transport = .init(&self.transport),
            .file_transport = .init(&self.transport),
            .dir = self.directories.snapshots,
            .application = .{ .ptr = self, .vtable = &.{
                .enter = enter,
                .leave = leave,
                .apply = apply,
                .hold = hold,
                .restore = restore,
                .keep = .{ .has = hasPosition, .sync = sync },
            } },
        };
        const has_sync = self.options.has_sync;
        const is_alone = self.nodes_first.len == 1 and self.nodes_first.all()[0].state == .member;
        // Its database may have had tables before it was one of a group. Those that come later get
        // all of it with the first snapshot.
        const id = synod.group.node_id(self.options.id);
        if (is_alone) try Host.begin(self.io, gpa, id, has_sync, deps);

        var voters: [nodes_max]synod.types.NodeId = undefined;
        const configuration = synod.group.first_configuration(&self.nodes_first, &voters);
        try self.host.init(self.io, gpa, &self.hostOptions(), &configuration, deps);
        errdefer self.host.deinit(gpa);
        self.servers.tell_host();
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        try self.followServers();
    }

    fn hostOptions(self: *const Group) synod.host.Options {
        const options = &self.options;
        return .{
            .raft = .{
                .id = synod.group.node_id(options.id),
                .protocol_version = synod.types.protocol_version_current,
                .election_ticks = ticks_per_timeout,
                .heartbeat_ticks = 2,
                .voters_max = nodes_max,
                .learners_max = 1,
                .inflight_max = 64,
                .log_entries_max = entries_max,
                .log_bytes_max = options.log_bytes_max,
                .snapshot_entries_min = entries_max / 4 * 3,
                .snapshot_trailing = entries_max / 16,
                .reads_max = 64,
                .message_limits = limits,
            },
            .tick_ms = @max(1, options.timeout_ms / ticks_per_timeout),
            .record_bytes_max = options.recordLenMax(),
            .gather_bytes_max = gather_len_max,
            .files_sync = options.has_sync,
        };
    }

    /// Precondition: not running, and no session is open.
    pub fn close(self: *Group) void {
        const gpa = self.gpa;
        assert(self.pending.len == 0);
        self.pending.deinit(gpa);
        self.endFollowing();
        self.parts.close();
        self.storage.quorum = null;
        self.host.deinit(gpa);
        self.servers.deinit();
        self.transport.deinit(gpa);
        self.log.close(gpa);
        self.options.nodes.deinit(gpa);
        self.nodes_first.deinit(gpa);
        self.directories.close(self.io);
        gpa.destroy(self);
    }

    /// Meets the others of the group.
    pub fn start(self: *Group) !void {
        const io = self.io;
        const port = self.options.nodes.find(self.options.id).?.group_port;
        const address: Io.net.IpAddress = try .parse(self.options.host, port);
        self.listener = try listener_mod.listen(io, address, 128);
        errdefer self.listener.deinit(io);
        errdefer self.end();
        try self.tasks.concurrent(io, run, .{self});
        try self.tasks.concurrent(io, followLeadership, .{self});
        try self.tasks.concurrent(io, tidyUp, .{self});
        try self.tasks.concurrent(io, writeBack, .{self});
        try self.transport.start(&self.listener, self.host.receiver());
    }

    /// Lets another server lead, if this one does, before it stops: otherwise the others would find
    /// out only after the timeout, and nobody would take changes until then. Waiting longer than
    /// that would not help them.
    pub fn handOver(self: *Group) void {
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        const has_other = self.host.hand_over(.{ .duration = .{
            .raw = .fromMilliseconds(self.options.timeout_ms),
            .clock = .awake,
        } }) catch return;
        if (!has_other) log.info("no other server leads the group yet", .{});
    }

    /// Leaves the group for now. Whoever waits for a commit gets an error.
    pub fn stop(self: *Group) void {
        self.end();
        self.listener.deinit(self.io);
    }

    fn end(self: *Group) void {
        // First, as what has arrived waits for the host.
        self.transport.stop();
        self.host.stop();
        self.giveUp();
        self.tasks.cancel(self.io);
    }

    /// The host does nothing any more.
    fn giveUp(self: *Group) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.stopLeading();
        self.takeBack(.unknown);
    }

    fn run(self: *Group) Io.Cancelable!void {
        self.host.run() catch |err| {
            if (err == error.Canceled) return error.Canceled;
            log.err("the log of the group has failed, so the server ends: {t}", .{
                self.log.fault orelse err,
            });
            self.fail();
        };
    }

    /// The disk may not have what this server has promised.
    fn fail(self: *Group) void {
        self.failure.store(true, .release);
        self.giveUp();
        self.clients.drop(.after_answer);
        self.clients.ended.set(self.io);
    }

    // ── What sessions ask: `Quorum` ───────────────

    fn quorum(self: *Group) Quorum {
        return .{ .context = self, .vtable = &.{
            .leads = leadsQuorum,
            .awaitNewest = awaitNewest,
            .begin = begin,
            .commit = commit,
            .look = look,
        } };
    }

    fn look(context: *anyopaque, arena: Allocator) Allocator.Error!quorum_mod.State {
        const self: *Group = @ptrCast(@alignCast(context));
        const node = self.host.status_now().node;
        const applied_at = self.applied_at.load(.monotonic);
        return .{
            .servers = try self.viewServers(arena),
            .log_index = @backingInt(node.last_index),
            .applied_index = @backingInt(node.applied_index),
            .applied_at = if (applied_at == 0) null else applied_at,
        };
    }

    /// Whether this server takes changes.
    pub fn leads(self: *const Group) bool {
        return self.is_leading.load(.acquire) and self.host.leads();
    }

    fn leadsQuorum(context: *anyopaque) bool {
        const self: *Group = @ptrCast(@alignCast(context));
        return self.leads();
    }

    fn awaitNewest(context: *anyopaque) Quorum.Error!void {
        const self: *Group = @ptrCast(@alignCast(context));
        if (!self.leads()) return error.NotLeader;
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        // It takes until this server knows whether it leads, and that is not for long.
        self.host.read_barrier() catch return error.NotLeader;
    }

    /// The session has the transaction of the store, so nothing of another server is applied now,
    /// and what was applied before is in it, as is all that is on its way. If this server leads,
    /// that is all there is in the log.
    fn begin(context: *anyopaque) Quorum.Error!u64 {
        const self: *Group = @ptrCast(@alignCast(context));
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const now = self.host.leadership();
        const is_leading = self.is_leading.load(.acquire);
        if (!is_leading or !now.ready or now.term != self.term) return error.NotLeader;
        return @backingInt(self.term);
    }

    fn commit(
        context: *anyopaque,
        transaction: *Transaction,
        token: u64,
    ) Quorum.Error!Quorum.Outcome {
        const self: *Group = @ptrCast(@alignCast(context));
        const io = self.io;
        const guard: Uncancelable = .begin(io);
        defer guard.end();
        var pending: Pending = .{ .transaction = transaction, .position = undefined };
        {
            errdefer transaction.rollback(io);
            const term: Term = @fromBackingInt(token);
            if (!try self.appendChanges(&pending, term)) {
                // The client may hear of what it has read.
                transaction.await_base(io) catch |err| return baseError(err);
                transaction.rollback(io);
                return .unchanged;
            }
        }
        const outcome = self.awaitOutcome(&pending);
        // The store knows by now, so this does not wait.
        if (transaction.commit_finish(io)) |_| {
            assert(outcome == .committed);
        } else |_| {
            assert(outcome != .committed);
            transaction.rollback(io);
        }
        return switch (outcome) {
            .committed => .committed,
            .lost => error.CommitLost,
            .unknown => error.CommitUnknown,
            .failed => error.StorageFailed,
        };
    }

    /// Puts what the transaction has changed into the log. False if that is nothing.
    fn appendChanges(self: *Group, pending: *Pending, term: Term) Quorum.Error!bool {
        var record: std.ArrayList(u8) = .empty;
        defer record.deinit(self.gpa);
        const len_max = self.options.recordLenMax();
        const has_changed = pending.transaction.write_changes(
            self.io,
            self.gpa,
            &record,
            len_max,
        ) catch |err| {
            if (err != error.ChangesTooLong) return changesError(err);
            try self.appendParts(pending, term, &record);
            return true;
        };
        if (has_changed) try self.append(record.items, pending, term, true);
        return has_changed;
    }

    /// One record for each part. `record` is where they are put together.
    fn appendParts(
        self: *Group,
        pending: *Pending,
        term: Term,
        record: *std.ArrayList(u8),
    ) Quorum.Error!void {
        const len_max = @min(self.options.recordLenMax(), part_len_max) - Part.size;
        var changes = pending.transaction.changes_in_parts() catch |err| return changesError(err);
        defer changes.deinit();
        var part: Part = .{ .index = 0, .is_last = false };
        while (!part.is_last) : (part.index += 1) {
            record.clearRetainingCapacity();
            const head = try record.addManyAsArray(self.gpa, Part.size);
            head.* = @splat(0);
            // The last one can be without any change
            _ = changes.next(self.io, self.gpa, record, len_max) catch |err|
                return changesError(err);
            part.is_last = changes.is_over;
            part.write(record.items[0..Part.size]);
            try self.append(record.items, pending, term, part.is_last);
        }
    }

    fn append(
        self: *Group,
        record: []const u8,
        pending: *Pending,
        term: Term,
        is_last: bool,
    ) Quorum.Error!void {
        const io = self.io;
        const transaction = pending.transaction;
        // Both without the lock: nothing would be applied meanwhile, which is what they wait for.
        if (is_last) transaction.log_ahead(io, pages_waiting_max) catch |err| return baseError(err);
        self.host.room_wait() catch |err| return appendError(err);
        const proposed = proposed: {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            // What it is built on is not in the log then.
            if (transaction.has_lost_base(io)) return error.CommitLost;
            try self.pending.ensureUnusedCapacity(self.gpa, 1);
            const position = self.host.append_in(term, record) catch |err| return appendError(err);
            if (!is_last) return;
            pending.position = position;
            notePosition(transaction, position);
            transaction.propose(io) catch |err| break :proposed err;
            if (self.pending.back()) |last| assert(last.position.term == position.term);
            self.pending.pushBackAssumeCapacity(pending);
        };
        // The others get it, so nothing can be built here that is not built on it.
        proposed catch |err| {
            log.err("could not keep a commit that the group may have, so the server ends: {t}", .{
                err,
            });
            self.fail();
            return error.CommitUnknown;
        };
    }

    /// What a transaction is built on did not come to be, or the disk has failed.
    fn baseError(err: strata.store.Error) Quorum.Error {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.Failed => error.CommitLost,
            else => error.StorageFailed,
        };
    }

    fn changesError(err: anyerror) Quorum.Error {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.StorageFailed,
        };
    }

    fn appendError(err: Host.AppendError) Quorum.Error {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.NotLeader, error.HostStopped => error.CommitLost,
            error.RecordTooLong => unreachable, // SAFETY: what makes them has the same limit.
            error.Canceled => unreachable, // SAFETY: `commit` is not cancelable.
        };
    }

    /// After this time without an outcome the client hears that nobody knows it, if this server
    /// does not lead any more. As long as it does, most of the others are there, or it is about to
    /// find out that they are not.
    const outcome_timeout: Io.Timeout = .{
        .duration = .{ .raw = .fromSeconds(10), .clock = .awake },
    };

    fn awaitOutcome(self: *Group, pending: *Pending) Pending.Outcome {
        const io = self.io;
        while (true) {
            pending.event.waitTimeout(io, outcome_timeout) catch |err| switch (err) {
                error.Canceled => unreachable, // The caller is not cancelable.
                error.Timeout => {},
            };
            // Whoever has set the event has it still in its hands before this.
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            if (pending.outcome) |outcome| return outcome;
            assert(self.pending.len > 0);
            if (self.leads()) {
                // See `followLeader`.
                assert(pending.position.term == self.term);
                continue;
            }
            self.takeBack(.unknown);
            return .unknown;
        }
    }

    /// The oldest commit that is on its way counts. Precondition: `mutex` held.
    fn settle(self: *Group) !void {
        const pending = self.pending.front().?;
        self.storage.store.settle(self.io, pending.transaction.lsn) catch |err| {
            self.storage.store.take_back(self.io);
            self.tellFirst(.failed);
            self.takeBack(.unknown);
            return err;
        };
        self.tellFirst(.committed);
    }

    /// The commits that are on their way do not count here, whether they come later or not.
    /// Precondition: `mutex` held.
    fn takeBack(self: *Group, outcome: Pending.Outcome) void {
        assert(outcome != .committed);
        self.storage.store.take_back(self.io);
        while (self.pending.len > 0) self.tellFirst(outcome);
    }

    /// Precondition: the store knows of it.
    fn tellFirst(self: *Group, outcome: Pending.Outcome) void {
        const pending = self.pending.popFront().?;
        assert(pending.outcome == null);
        pending.outcome = outcome;
        pending.event.set(self.io);
    }

    // ── Who leads ───────────────

    /// Lets the sessions change something when this server leads.
    fn followLeadership(self: *Group) Io.Cancelable!void {
        const io = self.io;
        var seen: Leadership = .{ .term = .zero, .leader = .none, .ready = false };
        while (true) {
            seen = self.host.leadership_wait(&seen) catch |err| switch (err) {
                error.HostStopped => return,
                error.Canceled => return error.Canceled,
            };
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            self.followLeader(seen);
        }
    }

    /// Precondition: `mutex` held.
    fn followLeader(self: *Group, now: Leadership) void {
        const is_leading = self.is_leading.load(.acquire);
        if (is_leading and now.ready and now.term == self.term) return;
        self.stopLeading();
        if (!now.ready) return;
        // This server has everything now that is in the log of older terms. A commit that is still
        // on its way is not there, so another server has led since. If that one had nothing to
        // write, only this tells of it, and others would go on building on the commit.
        if (self.pending.front()) |pending| {
            if (now.term.order(pending.position.term) == .gt) self.takeBack(.lost);
        }
        if (now.term.order(self.term_over) != .gt) return;
        // What another server had begun is over too, and the sessions need the store.
        self.endFollowing();
        self.term = now.term;
        self.is_leading.store(true, .release);
        log.info("this server leads the group now, term {d}", .{@backingInt(now.term)});
    }

    /// Precondition: `mutex` held.
    fn stopLeading(self: *Group) void {
        if (!self.is_leading.load(.acquire)) return;
        self.is_leading.store(false, .release);
        log.info("this server leads the group no more", .{});
        // They have to find the new leader. Whoever has a transaction open ends it by that, so that
        // the changes of the new leader can come in.
        self.clients.drop(.after_answer);
    }

    // ── The servers of the group ───────────────

    /// All servers, as this one sees them.
    pub fn viewServers(self: *Group, arena: Allocator) Allocator.Error![]quorum_mod.Server {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const servers = &self.servers;
        var others_buffer: synod.group.OthersBuffer = undefined;
        const others = servers.others(&others_buffer);
        const leader = servers.leader();
        const nodes = servers.nodes.all();
        const own_index = @backingInt(self.host.status_now().node.last_index);
        const views = try arena.alloc(quorum_mod.Server, nodes.len);
        for (nodes, views) |*node, *view| {
            const is_this = node.id == servers.id;
            view.* = .{
                .id = node.id,
                .host = try arena.dupe(u8, node.host),
                .port = node.port,
                .is_this = is_this,
                .is_leader = node == leader,
                .membership = switch (servers.membership_of(node)) {
                    inline else => |membership| @field(quorum_mod.Membership, @tagName(membership)),
                },
                .is_there = if (is_this) true else null,
                .log_index = if (is_this) own_index else null,
            };
            for (others) |*other| if (other.node == node) {
                view.is_there = other.is_there;
                view.log_index = other.matched_index;
            };
        }
        return views;
    }

    pub const ChangeError = synod.group.ChangeError || error{
        /// A client has had a transaction open for all this time.
        Timeout,
        CommitLost,
        CommitUnknown,
        StorageFailed,
    };

    const Change = union(enum) {
        add: *const Node,
        remove: u32,
        /// Those that the others do without by now.
        forget,
    };

    /// Takes a server in, or if it is there already, gives it another address. It has a vote when
    /// it has caught up: whoever leads sees to that.
    pub fn addServer(self: *Group, node: *const Node) ChangeError!void {
        return self.changeServers(.{ .add = node });
    }

    /// The others go on without this one, which can be the one that leads.
    pub fn removeServer(self: *Group, id: u32) ChangeError!void {
        return self.changeServers(.{ .remove = id });
    }

    /// A transaction that changes the page with the list.
    fn changeServers(self: *Group, change: Change) ChangeError!void {
        const io = self.io;
        const guard: Uncancelable = .begin(io);
        defer guard.end();
        var pages: Pages = .ofStore(self.gpa, io, &self.storage.store);
        defer pages.deinit();
        pages.quorum = self.quorum();
        const wait: Io.Duration = .fromSeconds(5);
        pages.begin(.{ .duration = .{ .raw = wait, .clock = .awake } }) catch |err|
            return changeError(err);
        // Nobody else can change the list now. `servers` has the change of the commit before.
        errdefer if (pages.is_writing) pages.rollback();
        pages.awaitBase() catch |err| return changeError(err);
        var next = try self.nextServers(change) orelse return pages.rollback();
        defer next.deinit(self.gpa);
        servers_mod.write(&pages, &next) catch |err| return changeError(err);
        pages.commit() catch |err| return changeError(err);
    }

    fn nextServers(self: *Group, change: Change) synod.group.ChangeError!?Nodes {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return switch (change) {
            .add => |node| try self.servers.with_node(node),
            .remove => |id| try self.servers.without_node(id),
            .forget => try self.servers.without_gone(),
        };
    }

    fn changeError(err: anyerror) ChangeError {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.NotLeader => error.NotLeader,
            error.Timeout => error.Timeout,
            error.CommitLost => error.CommitLost,
            error.CommitUnknown => error.CommitUnknown,
            else => error.StorageFailed,
        };
    }

    /// Now and then, takes the servers off the list that are gone, and deletes the parts of commits
    /// that are over. The host asks for `sync` only when its log is full, and they can be large.
    fn tidyUp(self: *Group) Io.Cancelable!void {
        const io = self.io;
        while (true) {
            try io.sleep(.fromMilliseconds(self.options.timeout_ms / 2), .awake);
            if (self.hasOldParts()) sync(self) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                self.fail();
                return;
            };
            if (!self.leads()) continue;
            {
                var next = self.nextServers(.forget) catch continue orelse continue;
                next.deinit(self.gpa);
            }
            self.changeServers(.forget) catch |err| switch (err) {
                error.NotLeader, error.Timeout => {},
                else => log.warn("could not note that a server is gone: {t}", .{err}),
            };
        }
    }

    /// Moves what the log of the database has into its file. A commit does not do that itself here,
    /// as the whole group waits for it, and a leader that is busy for long is taken for gone.
    fn writeBack(self: *Group) Io.Cancelable!void {
        while (true) {
            try self.log_is_long.wait(self.io);
            self.log_is_long.reset();
            self.storage.store.write_back_log(self.io);
        }
    }

    /// Goes by what the database says now. Precondition: `mutex` held.
    fn followServers(self: *Group) !void {
        var pages: Pages = .ofStore(self.gpa, self.io, &self.storage.store);
        defer pages.deinit();
        const text = try servers_mod.read(&pages) orelse return;
        if (std.mem.eql(u8, text.slice(), self.servers_seen.slice())) return;
        const id = self.options.id;
        const was_leaving = self.servers.own().state == .leaving;
        try self.servers.follow(try Nodes.parse_record(self.gpa, text.slice()));
        self.servers_seen = text;
        const own = self.servers.nodes.find(id) orelse return;
        if (own.state != .leaving or was_leaving) return;
        log.warn("the group goes on without this server, which gets no more changes", .{});
    }

    // ── What the group asks: `synod.host.Application` ──

    fn enter(ptr: *anyopaque) void {
        const self: *Group = @ptrCast(@alignCast(ptr));
        self.mutex.lockUncancelable(self.io);
    }

    fn leave(ptr: *anyopaque) void {
        const self: *Group = @ptrCast(@alignCast(ptr));
        self.mutex.unlock(self.io);
    }

    fn hasPosition(ptr: *anyopaque) Position {
        const self: *Group = @ptrCast(@alignCast(ptr));
        return self.has;
    }

    fn hasOldParts(self: *Group) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.parts.old.items.len > 0;
    }

    fn sync(ptr: *anyopaque) (StateMachine.ApplyError || Io.Cancelable)!void {
        const self: *Group = @ptrCast(@alignCast(ptr));
        const io = self.io;
        try self.syncing.lock(io);
        defer self.syncing.unlock(io);
        const guard: Uncancelable = .begin(io);
        defer guard.end();
        const what = what: {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            break :what self.parts.beginSync();
        };
        self.storage.store.sync(io) catch |err| {
            log.err("could not write the database: {t}", .{err});
            return error.StateMachineFailed;
        };
        self.syncParts(what) catch |err| {
            log.err("could not write the parts of a commit: {t}", .{err});
            return error.StateMachineFailed;
        };
    }

    fn syncParts(self: *Group, what: Parts.Sync) !void {
        try self.parts.sync(what);
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        try self.parts.endSync(what);
    }

    /// The changes of a commit, `record`, are in the log for good.
    fn apply(ptr: *anyopaque, record: []const u8, at: Position) StateMachine.ApplyError!void {
        const self: *Group = @ptrCast(@alignCast(ptr));
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        if (self.pending.front()) |pending| if (std.meta.eql(pending.position, at)) {
            // It would read the same after `record`, which was made of it.
            self.settle() catch |err| return applyError(err);
            return self.noteCommit(at);
        };
        const part: ?Part = .of(record);
        if (part) |head| if (!head.is_last and at.term == self.term) {
            // The session that has made the changes has them in its transaction.
            self.endFollowing();
            return self.keepPart(head, record, at);
        };
        // All of an older term comes before what is new, so the commits are not there.
        const pending = self.pending.front();
        const is_over = pending != null and at.term.order(pending.?.position.term) == .gt;
        self.makeWay(at, if (is_over) .lost else .unknown);
        if (part) |head| if (!head.is_last) {
            self.followPart(head, record) catch |err| return applyError(err);
            return self.keepPart(head, record, at);
        };
        const source: Source = if (part) |head|
            .{ .last_part = .{ .index = head.index, .changes = record[Part.size..] } }
        else
            .{ .record = record };
        self.replaceBy(source, at) catch |err| return applyError(err);
        return self.noteCommit(at);
    }

    fn keepPart(
        self: *Group,
        head: Part,
        record: []const u8,
        at: Position,
    ) StateMachine.ApplyError!void {
        self.parts.add(head, record[Part.size..], self.committed, at) catch |err|
            return applyError(err);
        self.has = at;
    }

    /// Precondition: `makeWay`.
    fn followPart(self: *Group, head: Part, record: []const u8) !void {
        if (head.index == 0) try self.beginFollowing();
        // If this server has led in between or started again, all comes with the last part.
        if (!self.is_following) return;
        self.follower.apply_changes(self.io, record[Part.size..]) catch |err| {
            self.endFollowing();
            return err;
        };
    }

    /// Becomes what another server had at some moment.
    fn restore(ptr: *anyopaque, reader: ?*Io.Reader, at: Position) StateMachine.RestoreError!void {
        const self: *Group = @ptrCast(@alignCast(ptr));
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        // Only applications that are ahead of the log start from nothing.
        const source = reader orelse return error.StateMachineFailed;
        // What is on its way can be among all that comes at once.
        self.makeWay(at, .unknown);
        self.replaceBy(.{ .database = source }, at) catch |err| {
            if (err == error.ReadFailed) return error.ReadFailed;
            return applyError(err);
        };
        log.info("got the database from another server of the group", .{});
        return self.noteCommit(at);
    }

    fn applyError(err: anyerror) StateMachine.ApplyError {
        const format = "could not apply a commit of the group: {t}. " ++
            "If the server that leads has a newer version, this one needs it too";
        log.err(format, .{err});
        return error.StateMachineFailed;
    }

    fn noteCommit(self: *Group, at: Position) StateMachine.ApplyError!void {
        self.committed = at;
        self.applied_at.store(Io.Clock.real.now(self.io).toMicroseconds(), .monotonic);
        self.has = at;
        self.parts.noteCommit();
        if (self.storage.store.is_write_back_due()) self.log_is_long.set(self.io);
        self.followServers() catch |err| {
            log.err("could not follow a change of the servers: {t}", .{err});
            return error.StateMachineFailed;
        };
    }

    /// Something comes, up to `at`, that no session of this server has done. So another server has
    /// led in the term of `at` or after it. `outcome` is what that says of commits on their way.
    fn makeWay(self: *Group, at: Position, outcome: Pending.Outcome) void {
        if (at.term.order(self.term_over) == .gt) self.term_over = at.term;
        self.stopLeading();
        self.takeBack(outcome);
    }

    /// Precondition: `makeWay`. Gives the mutex back while it waits for the store.
    fn beginFollowing(self: *Group) !void {
        self.endFollowing();
        const io = self.io;
        self.mutex.unlock(io);
        defer self.mutex.lockUncancelable(io);
        const store = &self.storage.store;
        // A session that has a transaction is about to end it.
        const patience: Io.Duration = .fromSeconds(1);
        const timeout: Io.Timeout = .{ .duration = .{ .raw = patience, .clock = .awake } };
        store.begin_write(&self.follower, io, timeout) catch |err| {
            if (err != error.Timeout) return err;
            // It may wait for a client that does not take its answer.
            self.clients.drop(.now);
            try store.begin_write(&self.follower, io, .none);
        };
        self.is_following = true;
    }

    /// The commit that `follower` was for does not come, or it cannot be done.
    fn endFollowing(self: *Group) void {
        if (self.is_following) self.follower.rollback(self.io);
        self.is_following = false;
    }

    const Source = union(enum) {
        record: []const u8,
        /// `index` others have come before it. They are done already if `is_following`.
        last_part: struct { index: u32, changes: []const u8 },
        database: *Io.Reader,
    };

    /// Precondition: `makeWay`. Gives the mutex back meanwhile, but nobody else needs what it uses.
    fn replaceBy(self: *Group, source: Source, at: Position) !void {
        const io = self.io;
        const has_parts = source == .last_part and self.is_following and
            source.last_part.index == self.parts.count();
        if (!has_parts) try self.beginFollowing();
        errdefer {
            self.endFollowing();
            self.parts.dropReceived();
        }
        {
            self.mutex.unlock(io);
            defer self.mutex.lockUncancelable(io);
            const transaction = &self.follower;
            switch (source) {
                .record => |record| try transaction.apply_changes(io, record),
                .last_part => |part| {
                    if (!has_parts) try self.parts.applyTo(transaction, part.index);
                    try transaction.apply_changes(io, part.changes);
                },
                .database => |reader| {
                    try self.parts.receive(reader, at);
                    try transaction.replace_all(io, reader);
                },
            }
        }
        // Nobody here knows whether the commit changes a table.
        const clock = &self.storage.schema_clock;
        clock.begin();
        defer clock.end();
        // With the mutex, so that nobody holds the database without `has` going with it.
        try commitWith(io, &self.follower, at);
        self.is_following = false;
    }

    /// The database knows then up to where it has the log. After an error the transaction is still
    /// to be rolled back.
    fn commitWith(io: Io, transaction: *Transaction, at: Position) !void {
        notePosition(transaction, at);
        try transaction.commit(io);
    }

    fn notePosition(transaction: *Transaction, at: Position) void {
        var note: strata.store.Note = @splat(0);
        std.mem.writeInt(u64, note[0..8], @backingInt(at.term), .little);
        std.mem.writeInt(u64, note[8..16], at.end, .little);
        transaction.note_set(note);
    }

    fn readPosition(io: Io, storage: *Storage) !Position {
        const note = try storage.readNote(io);
        return .{
            .term = @fromBackingInt(std.mem.readInt(u64, note[0..8], .little)),
            .end = std.mem.readInt(u64, note[8..16], .little),
        };
    }

    /// The database at some moment, to be sent to another server.
    const Copy = struct {
        gpa: Allocator,
        io: Io,
        snapshot: strata.store.Snapshot,
        /// Of the commit that comes after what is in the database.
        parts: ?Parts.Copy,

        fn write(ptr: *anyopaque, writer: *Io.Writer) Application.Held.WriteError!void {
            const self: *Copy = @ptrCast(@alignCast(ptr));
            self.writeAll(writer) catch |err| switch (err) {
                error.WriteFailed => return error.WriteFailed,
                error.Canceled => return error.Canceled,
                else => {
                    log.warn("could not read the database for another server: {t}", .{err});
                    return error.Abandoned;
                },
            };
        }

        fn writeAll(self: *Copy, writer: *Io.Writer) !void {
            if (self.parts) |*parts| try parts.write(self.io, writer);
            try self.snapshot.write_to(self.io, writer);
        }

        fn release(ptr: *anyopaque) void {
            const self: *Copy = @ptrCast(@alignCast(ptr));
            if (self.parts) |parts| parts.file.close(self.io);
            self.snapshot.end(self.io);
            self.gpa.destroy(self);
        }
    };

    fn hold(ptr: *anyopaque) StateMachine.ApplyError!Application.Held {
        const self: *Group = @ptrCast(@alignCast(ptr));
        const copy = self.gpa.create(Copy) catch return error.StateMachineFailed;
        errdefer self.gpa.destroy(copy);
        const parts = self.parts.copy() catch |err| return applyError(err);
        errdefer if (parts) |file| file.file.close(self.io);
        const snapshot = self.storage.store.begin_read(self.io) catch |err| return applyError(err);
        copy.* = .{ .gpa = self.gpa, .io = self.io, .snapshot = snapshot, .parts = parts };
        return .{ .ptr = copy, .vtable = &.{ .write = Copy.write, .release = Copy.release } };
    }
};

fn dropNobody(_: *anyopaque, _: Clients.How) void {}

/// Has only what `apply`, `hold`, `restore`, `sync` and `followLeader` use.
fn testGroup(storage: *Storage, dir: Io.Dir) !Group {
    const io = std.testing.io;
    var group: Group = undefined; // SAFETY: see above
    group.gpa = std.testing.allocator;
    group.io = io;
    group.storage = storage;
    // SAFETY: `dropNobody` needs neither.
    group.clients = .{ .context = undefined, .dropFn = dropNobody, .ended = undefined };
    group.mutex = .init;
    group.syncing = .init;
    group.is_leading = .init(false);
    group.term = .zero;
    group.term_over = .zero;
    group.pending = .empty;
    group.is_following = false;
    group.log_is_long = .unset;
    group.committed = try Group.readPosition(io, storage);
    group.parts = try .open(group.gpa, io, dir, true, group.committed);
    group.has = group.parts.position() orelse group.committed;
    return group;
}

/// What a session does in `Group.commit` until it waits, and after it.
const TestCommit = struct {
    transaction: Transaction = undefined,
    pending: Group.Pending = undefined,

    fn begin(self: *TestCommit, group: *Group, at: Position) !void {
        const io = group.io;
        try group.storage.store.begin_write(&self.transaction, io, .none);
        errdefer self.transaction.rollback(io);
        const page = try self.transaction.create(io, strata.store.page_type_min);
        self.transaction.release_edit(page);
        Group.notePosition(&self.transaction, at);
        self.pending = .{ .transaction = &self.transaction, .position = at };
        try self.transaction.propose(io);
        try group.pending.pushBack(group.gpa, &self.pending);
    }

    fn expect(self: *TestCommit, io: Io, outcome: ?Group.Pending.Outcome) !void {
        if (outcome != null) self.pending.event.waitUncancelable(io);
        try std.testing.expectEqual(outcome, self.pending.outcome);
        if (outcome == null) return;
        if (outcome == .committed) return self.transaction.commit_finish(io);
        try std.testing.expectError(error.Failed, self.transaction.commit_finish(io));
        self.transaction.rollback(io);
    }
};

/// What the host does with what comes from another server. It waits for the sessions whose commits
/// are lost, so it needs a thread of its own.
fn testFollow(group: *Group, record: ?[]const u8, database: []const u8, at: Position) !void {
    Group.enter(group);
    defer Group.leave(group);
    if (record) |bytes| return Group.apply(group, bytes, at);
    var reader: Io.Reader = .fixed(database);
    return Group.restore(group, &reader, at);
}

test "what becomes of commits when another server leads" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var own: silica.engine.Database = try .open(io, gpa, ":memory:", .{});
    defer own.close();
    var other: silica.engine.Database = try .open(io, gpa, ":memory:", .{});
    defer other.close();
    var transaction: Transaction = undefined;

    // The other server has the first commit, which counts, and then one of its own.
    var record: std.ArrayList(u8) = .empty;
    defer record.deinit(gpa);
    for (0..2) |_| {
        record.clearRetainingCapacity();
        try other.storage.store.begin_write(&transaction, io, .none);
        transaction.release_edit(try transaction.create(io, strata.store.page_type_min));
        try std.testing.expect(try transaction.write_changes(io, gpa, &record, 1 << 20));
        try transaction.commit(io);
    }
    var database: Io.Writer.Allocating = .init(gpa);
    defer database.deinit();
    {
        var snapshot = try other.storage.store.begin_read(io);
        defer snapshot.end(io);
        try snapshot.write_to(io, &database.writer);
    }

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var group = try testGroup(own.storage, tmp.dir);
    defer group.parts.close();
    defer group.pending.deinit(gpa);
    var term: u64 = 3;
    for ([_]Group.Pending.Outcome{ .lost, .unknown }) |expected| {
        defer term += 2;
        const after: Position = .{ .term = @fromBackingInt(term + 1), .end = 1 };
        var commits: [3]TestCommit = @splat(.{});
        for (&commits, 10..) |*commit, end| {
            try commit.begin(&group, .{ .term = @fromBackingInt(term), .end = end });
        }
        try testFollow(&group, "", "", commits[0].pending.position);
        try commits[0].expect(io, .committed);
        try commits[1].expect(io, null);
        try std.testing.expectEqual(2, group.pending.len);
        // Either a commit before which the log had no such ones, or all that it had until now, and
        // nobody can tell what that was.
        const bytes = if (expected == .lost) record.items else null;
        const written = database.written();
        var following = try io.concurrent(testFollow, .{ &group, bytes, written, after });
        for (commits[1..]) |*commit| try commit.expect(io, expected);
        try following.await(io);
        try std.testing.expectEqual(0, group.pending.len);
        try std.testing.expectEqual(after, try Group.readPosition(io, own.storage));
    }

    // The server that led in between has written nothing before this one leads again.
    var commit: TestCommit = .{};
    try commit.begin(&group, .{ .term = @fromBackingInt(term), .end = 10 });
    try own.storage.store.begin_write(&transaction, io, .none);
    const later: Term = @fromBackingInt(term + 1);
    group.followLeader(.{ .term = later, .leader = .none, .ready = false });
    try commit.expect(io, null);
    group.term_over = @fromBackingInt(term);
    group.followLeader(.{ .term = later, .leader = @fromBackingInt(1), .ready = true });
    try commit.expect(io, .lost);
    try std.testing.expectEqual(0, group.pending.len);
    try std.testing.expect(group.is_leading.load(.acquire));
    // What was begun on top of it is lost too, and the others can write again.
    try std.testing.expect(transaction.has_lost_base(io));
    transaction.rollback(io);
    try own.storage.store.begin_write(&transaction, io, .none);
    try std.testing.expect(!transaction.has_lost_base(io));
    transaction.rollback(io);
}

/// A server that leads, and what it puts into the log.
const TestLeader = struct {
    database: silica.engine.Database,
    arena_state: std.heap.ArenaAllocator,
    prng: std.Random.DefaultPrng,
    records: std.ArrayList(Record) = .empty,
    at: Position = .{ .term = @fromBackingInt(1), .end = 0 },

    const Record = struct { bytes: []const u8, at: Position };

    fn init(seed: u64) !TestLeader {
        const gpa = std.testing.allocator;
        return .{
            .database = try .open(std.testing.io, gpa, ":memory:", .{}),
            .arena_state = .init(gpa),
            .prng = .init(seed),
        };
    }

    fn deinit(self: *TestLeader) void {
        self.database.close();
        self.arena_state.deinit();
    }

    /// A commit that changes this many pages. In parts if `is_large`. If it `is_lost`, the last
    /// part does not come.
    fn commit(self: *TestLeader, pages_count: u32, is_large: bool, is_lost: bool) !void {
        const io = std.testing.io;
        const arena = self.arena_state.allocator();
        var transaction: Transaction = undefined; // SAFETY: `begin_write` sets it.
        try self.database.storage.store.begin_write(&transaction, io, .none);
        errdefer transaction.rollback(io);
        for (0..pages_count) |_| {
            const edit = try transaction.create(io, strata.store.page_type_min);
            defer transaction.release_edit(edit);
            const bytes = edit.bytes[edit.bytes.len / 2 ..];
            self.prng.random().bytes(bytes[0 .. bytes.len - 16]);
        }
        var changes = try transaction.changes_in_parts();
        defer changes.deinit();
        var part: Part = .{ .index = 0, .is_last = false };
        while (!part.is_last) : (part.index += 1) {
            var record: std.ArrayList(u8) = .empty;
            if (is_large) try record.appendNTimes(arena, 0, Part.size);
            const len_max: usize = if (is_large) 12_000 else 1 << 30;
            _ = try changes.next(io, arena, &record, len_max);
            part.is_last = changes.is_over;
            if (is_large) part.write(record.items[0..Part.size]);
            if (part.is_last and is_lost) break;
            self.at.end += record.items.len;
            try self.records.append(arena, .{ .bytes = record.items, .at = self.at });
        }
        if (is_lost) {
            // Another one leads now, and one more may have done so in between.
            self.at = .{ .term = @fromBackingInt(@backingInt(self.at.term) + 2), .end = 0 };
            return transaction.rollback(io);
        }
        try Group.commitWith(io, &transaction, self.at);
    }
};

test "a commit of the group leaves its log to another task" {
    const io = std.testing.io;
    var leader: TestLeader = try .init(5);
    defer leader.deinit();
    for (0..40) |_| try leader.commit(3, false, false);

    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buffer: [Io.Dir.max_path_bytes]u8 = undefined; // SAFETY: `realPath` writes it.
    const root = path_buffer[0..try tmp.dir.realPath(io, &path_buffer)];
    const path = try Io.Dir.path.join(std.testing.allocator, &.{ root, "app.db" });
    defer std.testing.allocator.free(path);
    var database: silica.engine.Database = try .open(io, std.testing.allocator, path, .{
        .is_of_group = true,
        .write_back_pages = 16,
    });
    defer database.close();
    const store = &database.storage.store;
    var group = try testGroup(database.storage, tmp.dir);
    defer group.parts.close();
    var task: ?Io.Future(Io.Cancelable!void) = null;
    defer if (task) |*future| future.cancel(io) catch {};

    for (leader.records.items, 0..) |record, number| {
        const write_backs = store.stats.write_backs;
        Group.enter(&group);
        defer Group.leave(&group);
        try Group.apply(&group, record.bytes, record.at);
        if (task != null) continue;
        try std.testing.expectEqual(write_backs, store.stats.write_backs);
        // By now the log is long, and nobody has done anything about it.
        if (number < 20) continue;
        try std.testing.expect(group.log_is_long.isSet());
        task = try io.concurrent(Group.writeBack, .{&group});
    }
    while (store.is_write_back_due() or group.log_is_long.isSet())
        try io.sleep(.fromMilliseconds(1), .awake);
    const result = task.?.cancel(io);
    task = null;
    try std.testing.expectError(error.Canceled, result);
    try std.testing.expect(store.stats.write_backs >= 1);
    try std.testing.expectEqual(null, store.stats.write_back_error);
}

/// The bytes of the whole database.
fn testCopy(arena: Allocator, storage: *Storage) ![]const u8 {
    var writer: Io.Writer.Allocating = .init(arena);
    var snapshot = try storage.store.begin_read(std.testing.io);
    defer snapshot.end(std.testing.io);
    try snapshot.write_to(std.testing.io, &writer.writer);
    return writer.written();
}

/// Two servers, one of which follows a `TestLeader`. The other one takes its place now and then.
const TestFollowers = struct {
    databases: [2]silica.engine.Database,
    directories: [2]std.testing.TmpDir,
    groups: [2]Group,
    which: usize = 0,
    prng: std.Random.DefaultPrng,
    /// How much of the file with the parts is on the disk for good.
    synced: [2]struct { number: u64, size: u64 } = @splat(.{ .number = 0, .size = 0 }),

    const Event = enum { restart, power_failure, sync, move, lead, nothing };

    fn init(self: *TestFollowers, seed: u64) !void {
        const io = std.testing.io;
        self.* = .{
            .databases = undefined, // SAFETY: set below
            .directories = undefined, // SAFETY: set below
            .groups = undefined, // SAFETY: set below
            .prng = .init(seed),
        };
        for (&self.databases, &self.directories, &self.groups) |*database, *directory, *group| {
            database.* = try .open(io, std.testing.allocator, ":memory:", .{});
            directory.* = std.testing.tmpDir(.{ .iterate = true });
            group.* = try testGroup(database.storage, directory.dir);
        }
    }

    fn deinit(self: *TestFollowers) void {
        for (&self.databases, &self.directories, &self.groups) |*database, *directory, *group| {
            group.endFollowing();
            group.parts.close();
            directory.cleanup();
            database.close();
        }
    }

    fn follow(self: *TestFollowers, records: []const TestLeader.Record) !void {
        const random = self.prng.random();
        while (true) {
            var group = &self.groups[self.which];
            const record = for (records) |*record| {
                if (record.at.order(group.has) == .gt) break record;
            } else return;
            try self.happen(random.enumValue(Event), record);
            group = &self.groups[self.which];
            // It can have less now, or be the other one, which has more.
            const is_next = for (records) |*other| {
                if (other.at.order(group.has) == .gt) break other == record;
            } else false;
            if (!is_next) continue;
            // It may have been the leader when it got the parts.
            if (random.uintLessThan(u32, 8) == 0) group.term = record.at.term;
            Group.enter(group);
            defer Group.leave(group);
            try Group.apply(group, record.bytes, record.at);
            try std.testing.expectEqual(record.at, group.has);
        }
    }

    fn happen(self: *TestFollowers, event: Event, next: *const TestLeader.Record) !void {
        const io = std.testing.io;
        const group = &self.groups[self.which];
        switch (event) {
            .restart, .power_failure => {
                if (event == .power_failure) try self.losePart(group);
                group.endFollowing();
                group.parts.close();
                const directory = self.directories[self.which].dir;
                group.* = try testGroup(group.storage, directory);
            },
            .sync => {
                try Group.sync(group);
                try std.testing.expectEqual(0, group.parts.old.items.len);
                self.noteSynced();
            },
            .move => try self.move(),
            .lead => {
                // Only when nothing can come any more from the leader before
                if (next.at.term.order(group.has.term) != .gt) return;
                const term: Term = @fromBackingInt(@backingInt(next.at.term) - 1);
                if (term.order(group.has.term) != .gt) return;
                Group.enter(group);
                defer Group.leave(group);
                group.followLeader(.{ .term = term, .leader = .none, .ready = true });
                try std.testing.expect(group.is_leading.load(.acquire));
                // A session can begin.
                var transaction: Transaction = undefined; // SAFETY: `begin_write` sets it.
                try group.storage.store.begin_write(&transaction, io, .none);
                transaction.rollback(io);
            },
            .nothing => {},
        }
    }

    fn noteSynced(self: *TestFollowers) void {
        const current = self.groups[self.which].parts.current;
        self.synced[self.which] = if (current) |file|
            .{ .number = file.number, .size = file.size }
        else
            .{ .number = 0, .size = 0 };
    }

    /// Of what is not on the disk for good, a part is lost.
    fn losePart(self: *TestFollowers, group: *Group) !void {
        const file = if (group.parts.current) |*file| file else return;
        const synced = &self.synced[self.which];
        const start = if (synced.number == file.number) synced.size else 0;
        const size = self.prng.random().intRangeAtMost(u64, start, file.size);
        try file.file.setLength(std.testing.io, size);
    }

    /// The other one gets all from this one, and goes on.
    fn move(self: *TestFollowers) !void {
        const from = &self.groups[self.which];
        self.which ^= 1;
        const to = &self.groups[self.which];
        var writer: Io.Writer.Allocating = .init(std.testing.allocator);
        defer writer.deinit();
        {
            Group.enter(from);
            defer Group.leave(from);
            const held = try Group.hold(from);
            defer held.vtable.release(held.ptr);
            try held.vtable.write(held.ptr, &writer.writer);
        }
        Group.enter(to);
        defer Group.leave(to);
        // It would not ask for something that it has.
        if (to.has.order(from.has) != .lt) return;
        const bytes = writer.written();
        if (self.prng.random().boolean()) {
            // The file with it cannot be read any more in the middle.
            var broken = Io.Reader.failing;
            broken.buffer = bytes;
            broken.end = self.prng.random().uintLessThan(usize, bytes.len);
            const result = Group.restore(to, &broken, from.has);
            try std.testing.expectError(error.ReadFailed, result);
            try std.testing.expect(to.has.order(from.has) == .lt);
        }
        var reader: Io.Reader = .fixed(bytes);
        try Group.restore(to, &reader, from.has);
        try std.testing.expectEqual(from.has, to.has);
        self.noteSynced();
    }
};

test "commits in parts, and what can happen between two of them" {
    var leader: TestLeader = try .init(1);
    defer leader.deinit();
    const arena = leader.arena_state.allocator();
    try leader.commit(3, false, false);
    try leader.commit(40, true, false);
    try leader.commit(30, true, true);
    try leader.commit(2, false, false);
    try leader.commit(30, true, true);
    try leader.commit(50, true, false);
    try leader.commit(1, true, false);
    const expected = try testCopy(arena, leader.database.storage);
    try std.testing.expect(leader.records.items.len > 30);

    for (0..100) |seed| {
        errdefer std.debug.print("seed {d}\n", .{seed});
        var followers: TestFollowers = undefined; // SAFETY: `init` sets it.
        try followers.init(seed);
        defer followers.deinit();
        try followers.follow(leader.records.items);
        const found = try testCopy(arena, followers.groups[followers.which].storage);
        try std.testing.expectEqualSlices(u8, expected, found);
    }
}

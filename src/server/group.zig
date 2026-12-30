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
//!      meanwhile. `commit` puts what has changed into the log and waits.
//!   2. When most servers have it, the host calls `apply`. There the transaction of the session is
//!      still open, and it is committed as it is. On other servers `apply` makes the same changes
//!      in a transaction of its own.
//! If another server comes to lead in between, and has something else at that place in the log, the
//! transaction is rolled back, and the client is told that it has to be repeated.
//!
//! Allocation: `raft-log-size` for the log, which is in memory too, and each commit once more while
//! it is on its way.

const std = @import("std");
const silica = @import("silica");
const strata = @import("strata");
const synod = @import("synod");
const synod_strata = @import("synod_strata");
const listener_mod = @import("listener.zig");
const servers_mod = @import("servers.zig");

const Allocator = std.mem.Allocator;
const Application = synod.host.Application;
const Host = synod.host.Host;
const Io = std.Io;
const Leadership = synod.host.Leadership;
const Node = synod.group.Node;
const Nodes = synod.group.Nodes;
const Pages = silica.pages.Pages;
const Position = synod.host.Position;
const Quorum = silica.quorum.Quorum;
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

    /// How much one transaction can change. The log has to hold several.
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
    /// The commit that is on its way. There is only one, because its session has the only
    /// transaction of the store.
    pending: ?*Pending = null,
    /// The last commit in the database.
    has: Position,

    const Directories = struct {
        own: Io.Dir,
        log: Io.Dir,
        snapshots: Io.Dir,

        fn open(io: Io, path: []const u8) !Directories {
            const options: Io.Dir.CreateDirPathOpenOptions = .{
                .open_options = .{ .iterate = true },
            };
            const own = try Io.Dir.cwd().createDirPathOpen(io, path, options);
            errdefer own.close(io);
            // If a power failure took its name away, the server would come back without all that it
            // has agreed to.
            try syncDirectoryOf(io, path);
            const log_dir = try own.createDirPathOpen(io, "log", options);
            errdefer log_dir.close(io);
            const snapshots = try own.createDirPathOpen(io, "snapshots", options);
            return .{ .own = own, .log = log_dir, .snapshots = snapshots };
        }

        fn close(self: *const Directories, io: Io) void {
            self.snapshots.close(io);
            self.log.close(io);
            self.own.close(io);
        }

        fn syncDirectoryOf(io: Io, path: []const u8) !void {
            if (@import("builtin").os.tag == .windows) return;
            const parent = std.fs.path.dirname(path) orelse ".";
            const dir = try Io.Dir.cwd().openDir(io, parent, .{ .iterate = true });
            defer dir.close(io);
            const file: Io.File = .{ .handle = dir.handle, .flags = .{ .nonblocking = false } };
            try file.sync(io);
        }
    };

    /// A session waits for this in `commit`.
    const Pending = struct {
        /// Open until there is an outcome.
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
            .has = try readPosition(io, storage),
        };
        errdefer self.nodes_first.deinit(gpa);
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
        assert(self.pending == null);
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
        try self.tasks.concurrent(io, forgetServers, .{self});
        try self.transport.start(&self.listener, self.host.receiver());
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
        if (self.pending != null) self.settle(.unknown);
    }

    fn run(self: *Group) Io.Cancelable!void {
        self.host.run() catch |err| {
            if (err == error.Canceled) return error.Canceled;
            log.err("the log of the group has failed, so the server ends: {t}", .{
                self.log.fault orelse err,
            });
            self.failure.store(true, .release);
            self.giveUp();
            self.clients.drop(.after_answer);
            self.clients.ended.set(self.io);
        };
    }

    // ── What sessions ask: `Quorum` ───────────────

    fn quorum(self: *Group) Quorum {
        return .{ .context = self, .vtable = &.{
            .leads = leadsQuorum,
            .awaitNewest = awaitNewest,
            .begin = begin,
            .commit = commit,
        } };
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

    /// The session has the transaction of the store, so nothing is applied now, and what was
    /// applied before is in it. If this server leads, that is all there is in the log.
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
            var record: std.ArrayList(u8) = .empty;
            defer record.deinit(self.gpa);
            const len_max = self.options.recordLenMax();
            const has_changed = transaction.write_changes(io, self.gpa, &record, len_max);
            const is_unchanged = !(has_changed catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.ChangesTooLong => error.TransactionTooLarge,
                else => error.StorageFailed,
            });
            if (is_unchanged) {
                transaction.rollback(io);
                return .unchanged;
            }
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            assert(self.pending == null);
            const term: Term = @fromBackingInt(token);
            pending.position = self.host.append_in(term, record.items) catch |err|
                return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    error.NotLeader, error.HostStopped => error.CommitLost,
                    error.RecordTooLong => unreachable, // `write_changes` has the same limit.
                };
            self.pending = &pending;
        }
        return switch (self.awaitOutcome(&pending)) {
            .committed => .committed,
            .lost => error.CommitLost,
            .unknown => error.CommitUnknown,
            .failed => error.StorageFailed,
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
            assert(self.pending == pending);
            if (self.leads()) {
                // See `followLeader`.
                assert(pending.position.term == self.term);
                continue;
            }
            self.settle(.unknown);
            return .unknown;
        }
    }

    /// Ends the transaction that is on its way. Precondition: `mutex` held.
    fn settle(self: *Group, outcome: Pending.Outcome) void {
        const pending = self.pending.?;
        assert(pending.outcome == null);
        if (outcome != .committed) pending.transaction.rollback(self.io);
        pending.outcome = outcome;
        self.pending = null;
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
        // write, only this tells of it, and the commit would keep all others from writing.
        if (self.pending) |pending| {
            if (now.term.order(pending.position.term) == .gt) self.settle(.lost);
        }
        if (now.term.order(self.term_over) != .gt) return;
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

    /// A server of the group, as this one sees it.
    pub const ServerView = struct {
        id: u32,
        address: []const u8,
        role: enum { leader, follower },
        membership: synod.group.Membership,
        is_this: bool,
        /// Whether it has said something within `raft-timeout`. Only the leader hears from all.
        is_there: ?bool,
        /// How much of the log it has on its disk.
        log_index: ?u64,
    };

    pub const ServersBuffer = [nodes_max]ServerView;

    /// All servers. `arena` gets the addresses.
    pub fn viewServers(
        self: *Group,
        arena: Allocator,
        buffer: *ServersBuffer,
    ) error{OutOfMemory}![]ServerView {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const servers = &self.servers;
        var others_buffer: synod.group.OthersBuffer = undefined;
        const others = servers.others(&others_buffer);
        const leader = servers.leader();
        const nodes = servers.nodes.all();
        const own_index = @backingInt(self.host.status_now().node.last_index);
        for (nodes, buffer[0..nodes.len]) |*node, *view| {
            const is_this = node.id == servers.id;
            view.* = .{
                .id = node.id,
                .address = try std.fmt.allocPrint(arena, "{s}:{d}", .{ node.host, node.port }),
                .role = if (node == leader) .leader else .follower,
                .membership = servers.membership_of(node),
                .is_this = is_this,
                .is_there = if (is_this) true else null,
                .log_index = if (is_this) own_index else null,
            };
            for (others) |*other| if (other.node == node) {
                view.is_there = other.is_there;
                view.log_index = other.matched_index;
            };
        }
        return buffer[0..nodes.len];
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
        // Nobody else can change the list now.
        errdefer if (pages.is_writing) pages.rollback();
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

    /// Now and then, takes the servers off the list that are gone.
    fn forgetServers(self: *Group) Io.Cancelable!void {
        const io = self.io;
        while (true) {
            try io.sleep(.fromMilliseconds(self.options.timeout_ms / 2), .awake);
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

    fn sync(ptr: *anyopaque) (StateMachine.ApplyError || Io.Cancelable)!void {
        const self: *Group = @ptrCast(@alignCast(ptr));
        self.storage.store.sync(self.io) catch |err| {
            log.err("could not write the database: {t}", .{err});
            return error.StateMachineFailed;
        };
    }

    /// The changes of a commit, `record`, are in the log for good.
    fn apply(ptr: *anyopaque, record: []const u8, at: Position) StateMachine.ApplyError!void {
        const self: *Group = @ptrCast(@alignCast(ptr));
        const guard: Uncancelable = .begin(self.io);
        defer guard.end();
        if (self.pending) |pending| if (std.meta.eql(pending.position, at)) {
            // It would read the same after `record`, which was made of it.
            commitWith(self.io, pending.transaction, at) catch |err| {
                self.settle(.failed);
                return applyError(err);
            };
            self.settle(.committed);
            return self.noteApplied(at);
        };
        // All of an older term comes before what is new, so the commit is not there.
        const pending = self.pending;
        const is_over = pending != null and at.term.order(pending.?.position.term) == .gt;
        self.makeWay(at, if (is_over) .lost else .unknown);
        self.replaceBy(.{ .record = record }, at) catch |err| return applyError(err);
        return self.noteApplied(at);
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
        return self.noteApplied(at);
    }

    fn applyError(err: anyerror) StateMachine.ApplyError {
        log.err("could not apply a commit of the group: {t}", .{err});
        return error.StateMachineFailed;
    }

    fn noteApplied(self: *Group, at: Position) StateMachine.ApplyError!void {
        self.has = at;
        self.followServers() catch |err| {
            log.err("could not follow a change of the servers: {t}", .{err});
            return error.StateMachineFailed;
        };
    }

    /// Something comes, up to `at`, that no session of this server has done. So another server has
    /// led in the term of `at` or after it. `outcome` is what that says of a commit on its way.
    fn makeWay(self: *Group, at: Position, outcome: Pending.Outcome) void {
        if (at.term.order(self.term_over) == .gt) self.term_over = at.term;
        self.stopLeading();
        if (self.pending != null) self.settle(outcome);
    }

    const Source = union(enum) { record: []const u8, database: *Io.Reader };

    /// Precondition: `makeWay`. Gives the mutex back while it waits for the store.
    fn replaceBy(self: *Group, source: Source, at: Position) !void {
        const io = self.io;
        self.mutex.unlock(io);
        defer self.mutex.lockUncancelable(io);
        var transaction: Transaction = undefined;
        const store = &self.storage.store;
        // A session that has a transaction is about to end it.
        const patience: Io.Duration = .fromSeconds(1);
        const timeout: Io.Timeout = .{ .duration = .{ .raw = patience, .clock = .awake } };
        store.begin_write(&transaction, io, timeout) catch |err| {
            if (err != error.Timeout) return err;
            // It may wait for a client that does not take its answer.
            self.clients.drop(.now);
            try store.begin_write(&transaction, io, .none);
        };
        errdefer transaction.rollback(io);
        switch (source) {
            .record => |record| try transaction.apply_changes(io, record),
            .database => |reader| try transaction.replace_all(io, reader),
        }
        try commitWith(io, &transaction, at);
    }

    /// The database knows then up to where it has the log. After an error the transaction is still
    /// to be rolled back.
    fn commitWith(io: Io, transaction: *Transaction, at: Position) !void {
        var note: strata.store.Note = @splat(0);
        std.mem.writeInt(u64, note[0..8], @backingInt(at.term), .little);
        std.mem.writeInt(u64, note[8..16], at.end, .little);
        transaction.note_set(note);
        try transaction.commit(io);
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

        fn write(ptr: *anyopaque, writer: *Io.Writer) Application.Held.WriteError!void {
            const self: *Copy = @ptrCast(@alignCast(ptr));
            self.snapshot.write_to(self.io, writer) catch |err| switch (err) {
                error.WriteFailed => return error.WriteFailed,
                error.Canceled => return error.Canceled,
                else => {
                    log.warn("could not read the database for another server: {t}", .{err});
                    return error.Abandoned;
                },
            };
        }

        fn release(ptr: *anyopaque) void {
            const self: *Copy = @ptrCast(@alignCast(ptr));
            self.snapshot.end(self.io);
            self.gpa.destroy(self);
        }
    };

    fn hold(ptr: *anyopaque) StateMachine.ApplyError!Application.Held {
        const self: *Group = @ptrCast(@alignCast(ptr));
        const copy = self.gpa.create(Copy) catch return error.StateMachineFailed;
        errdefer self.gpa.destroy(copy);
        const snapshot = self.storage.store.begin_read(self.io) catch |err| return applyError(err);
        copy.* = .{ .gpa = self.gpa, .io = self.io, .snapshot = snapshot };
        return .{ .ptr = copy, .vtable = &.{ .write = Copy.write, .release = Copy.release } };
    }
};

test "what becomes of a commit when another server leads" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var own: silica.engine.Database = try .open(io, gpa, ":memory:", .{});
    defer own.close();
    var other: silica.engine.Database = try .open(io, gpa, ":memory:", .{});
    defer other.close();
    var transaction: Transaction = undefined;

    var record: std.ArrayList(u8) = .empty;
    defer record.deinit(gpa);
    try other.storage.store.begin_write(&transaction, io, .none);
    transaction.release_edit(try transaction.create(io, strata.store.page_type_min));
    try std.testing.expect(try transaction.write_changes(io, gpa, &record, 1 << 20));
    try transaction.commit(io);
    var database: Io.Writer.Allocating = .init(gpa);
    defer database.deinit();
    {
        var snapshot = try other.storage.store.begin_read(io);
        defer snapshot.end(io);
        try snapshot.write_to(io, &database.writer);
    }

    // Only what `apply`, `restore` and `followLeader` use.
    var group: Group = undefined;
    group.gpa = gpa;
    group.io = io;
    group.storage = own.storage;
    group.mutex = .init;
    group.is_leading = .init(false);
    group.term_over = .zero;
    const before: Position = .{ .term = @fromBackingInt(3), .end = 10 };
    const after: Position = .{ .term = @fromBackingInt(4), .end = 1 };
    for ([_]Group.Pending.Outcome{ .lost, .unknown }) |expected| {
        try own.storage.store.begin_write(&transaction, io, .none);
        var pending: Group.Pending = .{ .transaction = &transaction, .position = before };
        group.pending = &pending;
        Group.enter(&group);
        defer Group.leave(&group);
        if (expected == .lost) {
            // The log had no such commit before this one.
            try Group.apply(&group, record.items, after);
        } else {
            // All that the log had until now, and nobody can tell what that was.
            var reader: Io.Reader = .fixed(database.written());
            try Group.restore(&group, &reader, after);
        }
        try std.testing.expectEqual(expected, pending.outcome);
        try std.testing.expect(group.pending == null);
    }

    // The server that led in between has written nothing before this one leads again.
    try own.storage.store.begin_write(&transaction, io, .none);
    var pending: Group.Pending = .{ .transaction = &transaction, .position = before };
    group.pending = &pending;
    group.followLeader(.{ .term = after.term, .leader = .none, .ready = false });
    try std.testing.expectEqual(null, pending.outcome);
    group.term_over = before.term;
    group.followLeader(.{ .term = after.term, .leader = @fromBackingInt(1), .ready = true });
    try std.testing.expectEqual(.lost, pending.outcome);
    try std.testing.expect(group.pending == null);
    try std.testing.expect(group.is_leading.load(.acquire));
    // The others can write again
    try own.storage.store.begin_write(&transaction, io, .none);
    transaction.rollback(io);
}

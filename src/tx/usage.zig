//! What the sessions of a database have done since it was opened: how often they have read and
//! changed each table, and how often an index has helped them. For `pg_stat_database`,
//! `pg_stat_all_tables` and `pg_stat_all_indexes`.
//!
//! Only in memory: the numbers begin again when the last session has closed the database.
//!
//! A table or an index is known by the root page of its tree, which also an operator of a query
//! knows. A session keeps what it counts until its transaction ends, so that it comes here once for
//! each, and not for each row.
//!
//! Thread-safety: the functions of `Usage` can be called from any thread, those of a `Session` only
//! from the one that runs its statements.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const assert = std.debug.assert;

const Facts = @import("activity.zig").Facts;

/// A root page.
pub const Tree = u32;

pub const Counts = struct {
    /// Of a table: how often a query has read all of it, and how many rows that gave.
    scans: u64 = 0,
    scanned: u64 = 0,
    /// Of an index: how often a query has looked for something in it, and what it has found.
    searches: u64 = 0,
    found: u64 = 0,
    /// The rows that were read from the table for it. A table has here those that several of its
    /// indexes have found together.
    fetched: u64 = 0,
    inserted: u64 = 0,
    updated: u64 = 0,
    deleted: u64 = 0,
    analyzed: u64 = 0,
    /// Rows that have changed since ANALYZE.
    changed_since: u64 = 0,
    /// Moments, in microseconds since 1970.
    scanned_at: ?i64 = null,
    searched_at: ?i64 = null,
    analyzed_at: ?i64 = null,

    fn add(self: *Counts, other: *const Counts, now: i64) void {
        if (other.analyzed > 0) self.changed_since = 0;
        inline for (@typeInfo(Counts).@"struct".field_names) |name| {
            if (@FieldType(Counts, name) == u64) @field(self, name) +|= @field(other, name);
        }
        if (other.scans > 0) self.scanned_at = now;
        if (other.searches > 0) self.searched_at = now;
        if (other.analyzed > 0) self.analyzed_at = now;
    }
};

pub const Totals = struct {
    commits: u64 = 0,
    rollbacks: u64 = 0,
    /// Rows that scans gave, and entries that indexes have found.
    returned: u64 = 0,
    fetched: u64 = 0,
    inserted: u64 = 0,
    updated: u64 = 0,
    deleted: u64 = 0,
    /// Statements that had to end because sessions waited for each other.
    deadlocks: u64 = 0,

    fn add(self: *Totals, counts: *const Counts) void {
        self.returned +|= counts.scanned +| counts.found;
        self.fetched +|= counts.fetched;
        self.inserted +|= counts.inserted;
        self.updated +|= counts.updated;
        self.deleted +|= counts.deleted;
    }
};

/// How long the sessions were there, in microseconds.
pub const Sessions = struct {
    count: u64 = 0,
    micros: i64 = 0,
    active_micros: i64 = 0,
    idle_in_transaction_micros: i64 = 0,

    pub fn add(self: *Sessions, io: Io, facts: *const Facts) void {
        self.count += 1;
        self.micros +|= @max(nowIn(io) - facts.began_at, 0);
        self.active_micros +|= facts.active_micros;
        self.idle_in_transaction_micros +|= facts.idle_in_transaction_micros;
    }
};

/// Of what follows the commits into an archive (`src/archive/archive.zig`).
pub const Archive = struct {
    /// How often it has written something.
    count: u64 = 0,
    /// The last commit that it has, and when it has looked last whether there is a later one.
    lsn: ?u64 = null,
    reached_at: ?i64 = null,
    failure_count: u64 = 0,
    failed_lsn: ?u64 = null,
    failed_at: ?i64 = null,
    /// When the numbers have begun, if not with the database.
    began_at: ?i64 = null,
};

pub const Usage = struct {
    mutex: Io.Mutex = .init,
    trees: std.AutoHashMapUnmanaged(Tree, Counts) = .empty,
    totals: Totals = .{},
    /// Those that are closed.
    sessions: Sessions = .{},
    archive: Archive = .{},
    // Moments, in microseconds since 1970: when the database was opened, and when the numbers have
    // begun.
    opened_at: i64,
    began_at: i64,
    /// What the cache had counted when the numbers began.
    cache_before: Cache = .{},
    /// The same for what writes pages into the file, and when that was.
    writer_before: Writer = .{},
    writer_began_at: ?i64 = null,

    /// Pages that were in the cache, and those that came out of the file.
    pub const Cache = struct { hits: u64 = 0, misses: u64 = 0 };

    /// How often the pages of commits went into the file, how many, and how many came out of it.
    pub const Writer = struct { times: u64 = 0, pages: u64 = 0, read: u64 = 0 };

    pub fn init(io: Io) Usage {
        const now = nowIn(io);
        return .{ .opened_at = now, .began_at = now };
    }

    pub fn deinit(self: *Usage, gpa: Allocator) void {
        self.trees.deinit(gpa);
        self.* = undefined;
    }

    pub fn countsOf(self: *Usage, io: Io, tree: Tree) Counts {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.trees.get(tree) orelse .{};
    }

    pub const Shown = struct {
        totals: Totals,
        sessions: Sessions,
        archive: Archive,
        began_at: i64,
        cache_before: Cache,
        writer_before: Writer,
        writer_began_at: ?i64,
    };

    pub fn read(self: *Usage, io: Io) Shown {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return .{
            .totals = self.totals,
            .sessions = self.sessions,
            .archive = self.archive,
            .began_at = self.began_at,
            .cache_before = self.cache_before,
            .writer_before = self.writer_before,
            .writer_began_at = self.writer_began_at,
        };
    }

    pub fn noteSession(self: *Usage, io: Io, facts: *const Facts) void {
        if (facts.kind == .server) return;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.sessions.add(io, facts);
    }

    pub fn noteDeadlock(self: *Usage, io: Io) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.totals.deadlocks += 1;
    }

    /// The archive has everything up to a commit.
    pub fn noteArchived(self: *Usage, io: Io, lsn: u64) void {
        const now = nowIn(io);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const archive = &self.archive;
        if (archive.lsn != lsn) archive.count += 1;
        archive.lsn = lsn;
        archive.reached_at = now;
    }

    /// `lsn` is the commit that it has not.
    pub fn noteArchiveFailure(self: *Usage, io: Io, lsn: u64) void {
        const now = nowIn(io);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const archive = &self.archive;
        archive.failure_count += 1;
        archive.failed_lsn = lsn;
        archive.failed_at = now;
    }

    /// Begins the numbers of the archive again. What it has last is still so.
    pub fn resetArchive(self: *Usage, io: Io) void {
        const now = nowIn(io);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.archive.count = 0;
        self.archive.failure_count = 0;
        self.archive.began_at = now;
    }

    /// Begins the numbers of what writes pages into the file again. It has its own, which are
    /// `writer` now.
    pub fn resetWriter(self: *Usage, io: Io, writer: Writer) void {
        const now = nowIn(io);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.writer_before = writer;
        self.writer_began_at = now;
    }

    /// Begins all numbers again, but for those of the archive. The cache has its own, and has
    /// counted `cache` until now.
    pub fn reset(self: *Usage, io: Io, cache: Cache) void {
        const now = nowIn(io);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.trees.clearRetainingCapacity();
        self.totals = .{};
        self.sessions = .{};
        self.began_at = now;
        self.cache_before = cache;
    }
};

pub const Session = struct {
    io: Io,
    /// That of the storage.
    gpa: Allocator,
    usage: *Usage,
    pending: [room]Pending = undefined,
    pending_count: usize = 0,
    /// What did not fit in there.
    more: std.AutoHashMapUnmanaged(Tree, Counts) = .empty,
    /// What becomes of the trees that the transaction frees.
    moves: std.ArrayList(Move) = .empty,
    /// Whether a transaction has ended since `begin`.
    has_ended: bool = false,

    /// A statement seldom has more tables and indexes.
    const room = 16;

    const Pending = struct { tree: Tree, counts: Counts };

    const Move = struct { from: Tree, to: ?Tree };

    pub fn init(io: Io, gpa: Allocator, usage: *Usage) Session {
        return .{ .io = io, .gpa = gpa, .usage = usage };
    }

    pub fn deinit(self: *Session) void {
        self.moves.deinit(self.gpa);
        self.more.deinit(self.gpa);
        self.* = undefined;
    }

    /// What the transaction has done with a tree until now.
    pub fn soFar(self: *const Session, tree: Tree) Counts {
        var counts: Counts = self.more.get(tree) orelse .{};
        for (self.pending[0..self.pending_count]) |*own| {
            if (own.tree == tree) counts.add(&own.counts, 0);
        }
        return counts;
    }

    /// Where to add what the session does with a tree. Valid until the next call.
    pub fn of(self: *Session, tree: Tree) *Counts {
        assert(tree != 0);
        // Many rows one after the other are of the same table.
        var place = self.pending_count;
        while (place > 0) {
            place -= 1;
            const known = &self.pending[place];
            if (known.tree == tree) return &known.counts;
        }
        if (self.pending_count == room) self.makeRoom();
        const new = &self.pending[self.pending_count];
        self.pending_count += 1;
        new.* = .{ .tree = tree, .counts = .{} };
        return &new.counts;
    }

    pub fn noteScan(self: *Session, table: Tree, row_count: u64) void {
        const counts = self.of(table);
        counts.scans += 1;
        counts.scanned += row_count;
    }

    /// `found` counts the entries of the index, and `fetched` the rows read from the table.
    pub fn noteSearch(self: *Session, index: Tree, found: u64, fetched: u64) void {
        const counts = self.of(index);
        counts.searches += 1;
        counts.found += found;
        counts.fetched += fetched;
    }

    pub fn noteChange(
        self: *Session,
        table: Tree,
        comptime change: enum { inserted, updated, deleted },
    ) void {
        const counts = self.of(table);
        @field(counts, @tagName(change)) += 1;
        counts.changed_since += 1;
    }

    /// ANALYZE knows the table as it is now.
    pub fn noteAnalyze(self: *Session, table: Tree) void {
        const counts = self.of(table);
        counts.analyzed += 1;
        counts.changed_since = 0;
    }

    /// The transaction frees a tree. Another one can take its place, as when ALTER TABLE writes all
    /// rows again, and then it takes over the numbers.
    pub fn noteEnd(self: *Session, tree: Tree, next: ?Tree) void {
        // Without memory, the numbers stay those of whatever gets the page next.
        self.moves.append(self.gpa, .{ .from = tree, .to = next }) catch return;
    }

    /// What to give `rollbackTo`, where a savepoint begins.
    pub fn mark(self: *const Session) usize {
        return self.moves.items.len;
    }

    /// The trees that were freed since then are not.
    pub fn rollbackTo(self: *Session, place: usize) void {
        // A procedure can have ended the transaction since.
        if (place < self.moves.items.len) self.moves.shrinkRetainingCapacity(place);
    }

    /// Before each statement of the user.
    pub fn begin(self: *Session) void {
        self.has_ended = false;
    }

    /// A transaction has ended, or a statement outside of one.
    pub fn end(self: *Session, is_commit: bool) void {
        self.has_ended = true;
        self.usage.mutex.lockUncancelable(self.io);
        defer self.usage.mutex.unlock(self.io);
        const totals = &self.usage.totals;
        if (is_commit) totals.commits += 1 else totals.rollbacks += 1;
        if (is_commit) for (self.moves.items) |*move| self.carry(move);
        self.moves.clearRetainingCapacity();
        self.giveLocked();
    }

    fn carry(self: *Session, move: *const Move) void {
        const trees = &self.usage.trees;
        const known = trees.fetchRemove(move.from) orelse return;
        // There is room, because one has just gone.
        if (move.to) |to| trees.putAssumeCapacity(to, known.value);
    }

    fn makeRoom(self: *Session) void {
        for (self.pending[0..self.pending_count]) |*own| {
            // Whether there is memory for its numbers is none of the business of a statement.
            const place = self.more.getOrPut(self.gpa, own.tree) catch continue;
            if (!place.found_existing) place.value_ptr.* = .{};
            place.value_ptr.add(&own.counts, 0);
        }
        self.pending_count = 0;
    }

    fn giveLocked(self: *Session) void {
        if (self.pending_count == 0) return;
        const now = nowIn(self.io);
        var more = self.more.iterator();
        while (more.next()) |own| self.give(own.key_ptr.*, own.value_ptr, now);
        self.more.clearRetainingCapacity();
        for (self.pending[0..self.pending_count]) |*own| self.give(own.tree, &own.counts, now);
        self.pending_count = 0;
    }

    fn give(self: *Session, tree: Tree, counts: *const Counts, now: i64) void {
        self.usage.totals.add(counts);
        const place = self.usage.trees.getOrPut(self.gpa, tree) catch return;
        if (!place.found_existing) place.value_ptr.* = .{};
        place.value_ptr.add(counts, now);
    }
};

fn nowIn(io: Io) i64 {
    return Io.Clock.real.now(io).toMicroseconds();
}

const testing = std.testing;

test "the numbers of a transaction come together, and stay with their table" {
    const io = testing.io;
    var usage: Usage = .init(io);
    defer usage.deinit(testing.allocator);
    var session: Session = .init(io, testing.allocator, &usage);
    defer session.deinit();

    for (0..3) |_| session.noteChange(5, .inserted);
    session.noteChange(5, .deleted);
    session.noteSearch(6, 2, 1);
    try testing.expectEqual(0, usage.countsOf(io, 5).inserted);
    session.end(true);
    var counts = usage.countsOf(io, 5);
    try testing.expectEqual(3, counts.inserted);
    try testing.expectEqual(4, counts.changed_since);
    try testing.expectEqual(1, usage.countsOf(io, 6).searches);
    try testing.expect(usage.countsOf(io, 6).searched_at != null);
    try testing.expectEqual(null, counts.scanned_at);

    session.noteAnalyze(5);
    session.noteChange(5, .updated);
    session.end(true);
    try testing.expectEqual(1, usage.countsOf(io, 5).changed_since);

    // ALTER TABLE that is taken back, and one that is not.
    session.noteEnd(5, 7);
    session.end(false);
    try testing.expectEqual(3, usage.countsOf(io, 5).inserted);
    session.noteEnd(5, 7);
    session.noteEnd(6, null);
    session.end(true);
    try testing.expectEqual(0, usage.countsOf(io, 5).inserted);
    try testing.expectEqual(0, usage.countsOf(io, 6).searches);
    counts = usage.countsOf(io, 7);
    try testing.expectEqual(3, counts.inserted);

    const shown = usage.read(io);
    try testing.expectEqual(3, shown.totals.commits);
    try testing.expectEqual(1, shown.totals.rollbacks);
    try testing.expectEqual(2, shown.totals.returned);
    try testing.expectEqual(1, shown.totals.updated);
    usage.reset(io, .{});
    try testing.expectEqual(0, usage.read(io).totals.commits);
    try testing.expectEqual(0, usage.countsOf(io, 7).inserted);
}

test "a statement with more tables than there is room for" {
    const io = testing.io;
    var usage: Usage = .init(io);
    defer usage.deinit(testing.allocator);
    var session: Session = .init(io, testing.allocator, &usage);
    defer session.deinit();
    for (0..2) |_| for (1..100) |tree| session.noteScan(@intCast(tree), tree);
    session.end(true);
    for (1..100) |tree| {
        const counts = usage.countsOf(io, @intCast(tree));
        try testing.expectEqual(2, counts.scans);
        try testing.expectEqual(2 * tree, counts.scanned);
    }
    try testing.expectEqual(99 * 100, usage.read(io).totals.returned);
}

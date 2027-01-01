//! What the sessions of a database have to do with each other.
//!
//! Advisory locks: locks on numbers that mean something only to the applications that use them, as
//! PostgreSQL has them. Migration tools take one, so that two of them do not run at the same time.
//!
//! The sessions of a database share a `Locks`. A lock belongs to the session until it gives it
//! back, or to its transaction. A session can take a lock that it has once more. Whoever waits for
//! a lock gets it before those who came later, and a circle of sessions that wait for each other is
//! an error for the one that closes it.
//!
//! A session can also want another one to stop its statement or to leave. That one does so when it
//! looks at `wish`. `activity` says what each session does.
//!
//! Thread-safety: `Locks` and what the sessions have are behind one mutex, but for `wish` and
//! `activity`. The functions of a `Session` are for the thread that runs its statements.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const assert = std.debug.assert;

const activity_mod = @import("activity.zig");
const Activity = activity_mod.Activity;

/// A lock is on one BIGINT or on two INTEGERs. These are never the same one.
pub const Key = struct {
    /// The upper half of the BIGINT, or the first INTEGER.
    class: u32,
    /// The lower half, or the second INTEGER.
    object: u32,
    has_two_numbers: bool,

    pub fn ofNumber(number: i64) Key {
        const bits: u64 = @bitCast(number);
        return .{
            .class = @intCast(bits >> 32),
            .object = @truncate(bits),
            .has_two_numbers = false,
        };
    }

    pub fn ofPair(class: i32, object: i32) Key {
        return .{ .class = @bitCast(class), .object = @bitCast(object), .has_two_numbers = true };
    }
};

pub const Mode = enum {
    /// Several sessions can have it.
    shared,
    exclusive,

    fn excludes(self: Mode, other: Mode) bool {
        return self == .exclusive or other == .exclusive;
    }
};

/// How long a session keeps a lock.
pub const Keeping = enum { session, transaction };

pub const Error = Allocator.Error || Io.Cancelable || Io.Timeout.Error || error{
    DeadlockDetected,
    /// See `Session.wish`.
    Stopped,
};

/// What others want of a session.
pub const Wish = enum(u8) {
    none,
    /// To stop its statement.
    stop,
    /// To end.
    leave,
};

pub const Locks = struct {
    mutex: Io.Mutex = .init,
    /// Somebody has given a lock back, or waits no longer, or has a wish.
    changed: Io.Condition = .init,
    sessions: std.DoublyLinkedList = .{},
    /// The number of the newest session.
    session_number: u32 = 0,
    /// The turn of the last one who came to wait.
    turn: u64 = 0,

    /// The session leaves with `Session.leave`, before the end of `self`.
    pub fn join(self: *Locks, io: Io, gpa: Allocator) Allocator.Error!*Session {
        const session = try gpa.create(Session);
        const activity: Activity = .init(io);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.session_number = @max(1, self.session_number +% 1);
        session.* = .{
            .locks = self,
            .gpa = gpa,
            .number = self.session_number,
            .place = self.freePlace(),
            .activity = activity,
        };
        self.sessions.append(&session.node);
        return session;
    }

    fn freePlace(self: *Locks) u32 {
        var place: u32 = 1;
        while (self.hasPlace(place)) place += 1;
        return place;
    }

    fn hasPlace(self: *Locks, place: u32) bool {
        var sessions = self.iterate();
        return while (sessions.next()) |session| {
            if (session.place == place) break true;
        } else false;
    }

    /// Whether a session has this `Session.place`.
    pub fn isPlaceTaken(self: *Locks, io: Io, place: u32) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.hasPlace(place);
    }

    /// Tells a session what somebody wants of it. Returns whether it is there.
    pub fn ask(self: *Locks, io: Io, number: u32, wish: Wish) bool {
        assert(wish != .none);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const session = self.find(number) orelse return false;
        if (session.wish.load(.monotonic) != .leave) session.wish.store(wish, .monotonic);
        if (wish == .leave) if (session.host) |host| host.wake(host.context);
        self.changed.broadcast(io);
        return true;
    }

    /// Who has which lock, and who waits for one. The caller owns the result.
    pub fn list(self: *Locks, io: Io, gpa: Allocator) Allocator.Error![]Info {
        var infos: std.ArrayList(Info) = .empty;
        errdefer infos.deinit(gpa);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        var sessions = self.iterate();
        while (sessions.next()) |session| {
            var held = session.held.iterator();
            while (held.next()) |entry| for (std.enums.values(Mode)) |mode| {
                if (!entry.value_ptr.has(mode)) continue;
                try infos.append(gpa, .{
                    .session = session.number,
                    .key = entry.key_ptr.*,
                    .mode = mode,
                    .is_waiting = false,
                });
            };
            if (session.wait) |wait| try infos.append(gpa, .{
                .session = session.number,
                .key = wait.key,
                .mode = wait.mode,
                .is_waiting = true,
            });
        }
        return infos.toOwnedSlice(gpa);
    }

    /// What each session does. The caller owns the result.
    pub fn activities(self: *Locks, io: Io, gpa: Allocator) Allocator.Error![]Doing {
        var all: std.ArrayList(Doing) = .empty;
        errdefer all.deinit(gpa);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        var sessions = self.iterate();
        while (sessions.next()) |session| {
            const doing = try all.addOne(gpa);
            doing.* = .{ .session = session.number, .facts = session.activity.read(io) };
            if (session.wait) |*wait| {
                doing.facts.wait = .advisory_lock;
                doing.facts.wait_began_at = wait.began_at;
            }
        }
        return all.toOwnedSlice(gpa);
    }

    /// The sessions that one waits for, as `pg_blocking_pids` gives them. The caller owns the
    /// result.
    pub fn blockersOf(self: *Locks, io: Io, gpa: Allocator, number: u32) Allocator.Error![]u32 {
        var all: std.ArrayList(u32) = .empty;
        errdefer all.deinit(gpa);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const session = self.find(number) orelse return &.{};
        var others = self.iterate();
        while (others.next()) |other| {
            if (other.blocks(io, session)) try all.append(gpa, other.number);
        }
        return all.toOwnedSlice(gpa);
    }

    /// Whether a session has ended before `timeout`.
    pub fn awaitEnd(self: *Locks, io: Io, number: u32, timeout: Io.Timeout) Io.Cancelable!bool {
        const deadline = timeout.toDeadline(io);
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        while (self.find(number) != null) {
            self.changed.waitTimeout(io, &self.mutex, deadline) catch |err| switch (err) {
                error.Timeout => return self.find(number) == null,
                error.Canceled => return error.Canceled,
            };
        }
        return true;
    }

    fn find(self: *Locks, number: u32) ?*Session {
        var sessions = self.iterate();
        return while (sessions.next()) |session| {
            if (session.number == number) break session;
        } else null;
    }

    fn iterate(self: *Locks) Iterator {
        return .{ .node = self.sessions.first };
    }

    const Iterator = struct {
        node: ?*std.DoublyLinkedList.Node,

        fn next(self: *Iterator) ?*Session {
            const node = self.node orelse return null;
            self.node = node.next;
            return @fieldParentPtr("node", node);
        }
    };
};

pub const Info = struct { session: u32, key: Key, mode: Mode, is_waiting: bool };
pub const Doing = struct { session: u32, facts: activity_mod.Facts };

pub const Session = struct {
    locks: *Locks,
    gpa: Allocator,
    node: std.DoublyLinkedList.Node = .{},
    /// No other session that is there has the same one.
    number: u32,
    /// The same is true for this one, which is as small as it can be. The next session gets it
    /// again.
    place: u32,
    /// Each lock that the session has, however often.
    held: std.AutoHashMapUnmanaged(Key, Held) = .empty,
    /// The locks of the transaction, the newest one last.
    of_transaction: std.ArrayList(Taken) = .empty,
    wait: ?Wait = null,
    /// What others want of the session. They set it.
    wish: std.atomic.Value(Wish) = .init(.none),
    host: ?Host = null,
    activity: Activity,
    /// For `closesCircle`.
    is_reached: bool = false,
    is_looked_at: bool = false,

    /// Whoever gives the session its statements.
    pub const Host = struct {
        context: *anyopaque,
        /// The session has to leave, also if it has no statement. Comes from another thread, which
        /// has the mutex of the `Locks`.
        wake: *const fn (context: *anyopaque) void,
    };

    const Taken = struct { key: Key, mode: Mode };
    const Wait = struct { key: Key, mode: Mode, turn: u64, began_at: i64 };

    const Held = struct {
        /// How often the session has it.
        session: std.enums.EnumArray(Mode, u32) = .initFill(0),
        /// Whether the transaction has it.
        transaction: std.enums.EnumArray(Mode, bool) = .initFill(false),

        fn has(self: *const Held, mode: Mode) bool {
            return self.session.get(mode) > 0 or self.transaction.get(mode);
        }

        fn excludes(self: *const Held, mode: Mode) bool {
            return self.has(.exclusive) or (mode == .exclusive and self.has(.shared));
        }

        fn isEmpty(self: *const Held) bool {
            return !self.has(.shared) and !self.has(.exclusive);
        }
    };

    /// Gives back all locks and ends the session.
    pub fn leave(self: *Session, io: Io) void {
        assert(self.wait == null);
        {
            self.locks.mutex.lockUncancelable(io);
            defer self.locks.mutex.unlock(io);
            self.locks.sessions.remove(&self.node);
            self.locks.changed.broadcast(io);
        }
        self.held.deinit(self.gpa);
        self.of_transaction.deinit(self.gpa);
        self.gpa.destroy(self);
    }

    pub fn setHost(self: *Session, io: Io, host: Host) void {
        self.locks.mutex.lockUncancelable(io);
        defer self.locks.mutex.unlock(io);
        self.host = host;
    }

    /// The session has something else to do than what somebody wanted it to stop.
    pub fn goOn(self: *Session) void {
        _ = self.wish.cmpxchgStrong(.stop, .none, .monotonic, .monotonic);
    }

    /// The session does what it has to do before it leaves.
    pub fn forgetWishes(self: *Session) void {
        self.wish.store(.none, .monotonic);
    }

    /// The statement has to stop. A signal can call this in the middle of anything, so it takes no
    /// lock. A session that begins to sleep at the same moment can miss it, but not the next one.
    pub fn stopFromSignal(self: *Session, io: Io) void {
        _ = self.wish.cmpxchgStrong(.none, .stop, .monotonic, .monotonic);
        self.locks.changed.broadcast(io);
    }

    pub fn hasToLeave(self: *const Session) bool {
        return self.wish.load(.monotonic) == .leave;
    }

    /// Does nothing until `timeout`, or until somebody has a wish.
    pub fn sleep(self: *Session, io: Io, timeout: Io.Timeout) Io.Cancelable!void {
        const locks = self.locks;
        const deadline = timeout.toDeadline(io);
        self.activity.setWait(io, .sleep);
        defer self.activity.setWait(io, null);
        locks.mutex.lockUncancelable(io);
        defer locks.mutex.unlock(io);
        while (self.wish.load(.monotonic) == .none) {
            locks.changed.waitTimeout(io, &locks.mutex, deadline) catch |err| switch (err) {
                error.Timeout => return,
                error.Canceled => return error.Canceled,
            };
        }
    }

    /// Takes a lock, and waits for it until `timeout`. Without one, returns whether it has the lock
    /// now.
    pub fn take(
        self: *Session,
        io: Io,
        key: Key,
        mode: Mode,
        keeping: Keeping,
        timeout: ?Io.Timeout,
    ) Error!bool {
        self.locks.mutex.lockUncancelable(io);
        defer self.locks.mutex.unlock(io);
        try self.held.ensureUnusedCapacity(self.gpa, 1);
        try self.of_transaction.ensureUnusedCapacity(self.gpa, 1);
        if (!self.canHave(key, mode, null)) {
            try self.waitFor(io, key, mode, timeout orelse return false);
        }
        const entry = self.held.getOrPutAssumeCapacity(key);
        if (!entry.found_existing) entry.value_ptr.* = .{};
        const held = entry.value_ptr;
        switch (keeping) {
            .session => held.session.getPtr(mode).* +|= 1,
            .transaction => if (!held.transaction.get(mode)) {
                held.transaction.set(mode, true);
                self.of_transaction.appendAssumeCapacity(.{ .key = key, .mode = mode });
            },
        }
        return true;
    }

    fn waitFor(self: *Session, io: Io, key: Key, mode: Mode, timeout: Io.Timeout) Error!void {
        const locks = self.locks;
        locks.turn += 1;
        const turn = locks.turn;
        const now = Io.Clock.real.now(io).toMicroseconds();
        self.wait = .{ .key = key, .mode = mode, .turn = turn, .began_at = now };
        defer {
            self.wait = null;
            // Somebody may have waited only because this one came first.
            locks.changed.broadcast(io);
        }
        if (self.closesCircle(io)) return error.DeadlockDetected;
        const deadline = timeout.toDeadline(io);
        while (!self.canHave(key, mode, turn)) {
            if (self.wish.load(.monotonic) != .none) return error.Stopped;
            locks.changed.waitTimeout(io, &locks.mutex, deadline) catch |err| {
                if (err == error.Timeout and self.canHave(key, mode, turn)) return;
                return err;
            };
        }
    }

    /// Whether nobody else has the lock or stands before this session. `turn` is its own one if it
    /// waits already.
    fn canHave(self: *const Session, key: Key, mode: Mode, turn: ?u64) bool {
        const has_it = self.held.contains(key);
        var sessions = self.locks.iterate();
        while (sessions.next()) |other| {
            if (other == self) continue;
            if (other.held.getPtr(key)) |held| if (held.excludes(mode)) return false;
            if (!has_it and other.standsBefore(key, mode, turn)) return false;
        }
        return true;
    }

    fn standsBefore(self: *const Session, key: Key, mode: Mode, turn: ?u64) bool {
        const wait = self.wait orelse return false;
        if (turn) |own| if (wait.turn > own) return false;
        return std.meta.eql(wait.key, key) and wait.mode.excludes(mode);
    }

    /// Whether `other` waits for this session, for a lock or for its turn to change something.
    fn blocks(self: *Session, io: Io, other: *Session) bool {
        if (self == other) return false;
        const wait = other.wait orelse {
            if (other.activity.read(io).wait != .turn) return false;
            return self.activity.read(io).transaction != null;
        };
        if (self.held.getPtr(wait.key)) |held| if (held.excludes(wait.mode)) return true;
        return !other.held.contains(wait.key) and
            self.standsBefore(wait.key, wait.mode, wait.turn);
    }

    /// Whether one that this session waits for, or one that it waits for in turn, waits for this
    /// session. A circle can only come about when somebody begins to wait.
    fn closesCircle(self: *Session, io: Io) bool {
        var all = self.locks.iterate();
        while (all.next()) |session| {
            session.is_reached = session == self;
            session.is_looked_at = false;
        }
        while (true) {
            var sessions = self.locks.iterate();
            const one = while (sessions.next()) |session| {
                if (session.is_reached and !session.is_looked_at) break session;
            } else return false;
            one.is_looked_at = true;
            var others = self.locks.iterate();
            while (others.next()) |other| {
                if (!other.blocks(io, one)) continue;
                if (other == self) return true;
                other.is_reached = true;
            }
        }
    }

    /// The same for a session that has just begun to wait for its turn to change something.
    pub fn waitsInCircle(self: *Session, io: Io) bool {
        assert(self.wait == null);
        self.locks.mutex.lockUncancelable(io);
        defer self.locks.mutex.unlock(io);
        return self.closesCircle(io);
    }

    /// Gives back a lock of the session once. Returns whether it had it.
    pub fn giveBack(self: *Session, io: Io, key: Key, mode: Mode) bool {
        self.locks.mutex.lockUncancelable(io);
        defer self.locks.mutex.unlock(io);
        const held = self.held.getPtr(key) orelse return false;
        const count = held.session.getPtr(mode);
        if (count.* == 0) return false;
        count.* -= 1;
        self.forgetIfEmpty(io, key);
        return true;
    }

    /// Gives back all locks of the session. Those of the transaction stay.
    pub fn giveBackAll(self: *Session, io: Io) void {
        self.locks.mutex.lockUncancelable(io);
        defer self.locks.mutex.unlock(io);
        var held = self.held.iterator();
        while (held.next()) |entry| {
            entry.value_ptr.session = .initFill(0);
            // The place of an entry stays free, so the iterator goes on well.
            if (entry.value_ptr.isEmpty()) self.held.removeByPtr(entry.key_ptr);
        }
        self.locks.changed.broadcast(io);
    }

    /// The place of a savepoint for `giveBackTo`.
    pub fn mark(self: *const Session) usize {
        return self.of_transaction.items.len;
    }

    /// Gives back what the transaction has taken since a savepoint, or since its begin for 0.
    pub fn giveBackTo(self: *Session, io: Io, place: usize) void {
        if (self.of_transaction.items.len == place) return;
        self.locks.mutex.lockUncancelable(io);
        defer self.locks.mutex.unlock(io);
        while (self.of_transaction.items.len > place) {
            const taken = self.of_transaction.pop().?;
            self.held.getPtr(taken.key).?.transaction.set(taken.mode, false);
            self.forgetIfEmpty(io, taken.key);
        }
    }

    fn forgetIfEmpty(self: *Session, io: Io, key: Key) void {
        if (self.held.getPtr(key).?.isEmpty()) assert(self.held.remove(key));
        self.locks.changed.broadcast(io);
    }
};

// ── Tests ────────────────────────────

const testing = std.testing;
const test_io = testing.io;

const no_wait: ?Io.Timeout = null;

/// Sessions that share the locks of a database.
const Sample = struct {
    locks: Locks = .{},
    sessions: [4]*Session = undefined,

    fn init(self: *Sample) !void {
        self.* = .{};
        for (&self.sessions) |*session| session.* = try self.locks.join(test_io, testing.allocator);
    }

    fn deinit(self: *Sample) void {
        for (self.sessions) |session| session.leave(test_io);
        assert(self.locks.sessions.first == null);
    }

    /// Takes a lock in another thread.
    fn begin(self: *Sample, place: usize, key: Key, mode: Mode) !Io.Future(Error!bool) {
        const session = self.sessions[place];
        const forever: ?Io.Timeout = .none;
        const waiting = try test_io.concurrent(
            Session.take,
            .{ session, test_io, key, mode, .session, forever },
        );
        while (true) {
            self.locks.mutex.lockUncancelable(test_io);
            defer self.locks.mutex.unlock(test_io);
            if (session.wait != null) return waiting;
            self.locks.mutex.unlock(test_io);
            defer self.locks.mutex.lockUncancelable(test_io);
            try test_io.sleep(.fromMilliseconds(1), .awake);
        }
    }
};

test "one session has an exclusive lock, and several have a shared one" {
    var sample: Sample = undefined;
    try sample.init();
    defer sample.deinit();
    const a, const b, const c, _ = sample.sessions;
    const key: Key = .ofNumber(-7);
    try testing.expect(try a.take(test_io, key, .exclusive, .session, no_wait));
    try testing.expect(try a.take(test_io, key, .exclusive, .session, no_wait));
    try testing.expect(try a.take(test_io, key, .shared, .session, no_wait));
    for ([_]Mode{ .shared, .exclusive }) |mode| {
        try testing.expect(!try b.take(test_io, key, mode, .session, no_wait));
    }
    // The same bits, but another lock.
    try testing.expect(try b.take(test_io, .ofPair(-1, -7), .exclusive, .session, no_wait));

    try testing.expect(a.giveBack(test_io, key, .exclusive));
    try testing.expect(!try b.take(test_io, key, .shared, .session, no_wait));
    try testing.expect(a.giveBack(test_io, key, .exclusive));
    try testing.expect(!a.giveBack(test_io, key, .exclusive));
    try testing.expect(try b.take(test_io, key, .shared, .session, no_wait));
    try testing.expect(try c.take(test_io, key, .shared, .session, no_wait));
    try testing.expect(!try a.take(test_io, key, .exclusive, .session, no_wait));
    try testing.expect(b.giveBack(test_io, key, .shared));
    c.giveBackAll(test_io);
    try testing.expect(try a.take(test_io, key, .exclusive, .session, no_wait));
}

test "the locks of a transaction end with it or with a savepoint" {
    var sample: Sample = undefined;
    try sample.init();
    defer sample.deinit();
    const a, const b, _, _ = sample.sessions;
    const one: Key = .ofNumber(1);
    const two: Key = .ofNumber(2);
    try testing.expect(try a.take(test_io, one, .exclusive, .transaction, no_wait));
    const place = a.mark();
    // It has this one already, so the savepoint does not give it back.
    try testing.expect(try a.take(test_io, one, .exclusive, .transaction, no_wait));
    try testing.expect(try a.take(test_io, two, .exclusive, .transaction, no_wait));
    try testing.expect(!a.giveBack(test_io, two, .exclusive));
    a.giveBackTo(test_io, place);
    try testing.expect(try b.take(test_io, two, .exclusive, .session, no_wait));
    try testing.expect(!try b.take(test_io, one, .exclusive, .session, no_wait));
    try testing.expect(try a.take(test_io, one, .exclusive, .session, no_wait));
    a.giveBackTo(test_io, 0);
    try testing.expect(!try b.take(test_io, one, .exclusive, .session, no_wait));
    a.giveBackAll(test_io);
    try testing.expect(try b.take(test_io, one, .exclusive, .session, no_wait));
}

test "whoever waits gets a lock before those who come later" {
    var sample: Sample = undefined;
    try sample.init();
    defer sample.deinit();
    const a, const b, const c, const d = sample.sessions;
    const key: Key = .ofNumber(1);
    try testing.expect(try a.take(test_io, key, .shared, .session, no_wait));
    var second = try sample.begin(1, key, .exclusive);
    var third = try sample.begin(2, key, .shared);
    try testing.expect(!try d.take(test_io, key, .shared, .session, no_wait));
    // One who has it can have it again.
    try testing.expect(try a.take(test_io, key, .shared, .session, no_wait));

    const infos = try sample.locks.list(test_io, testing.allocator);
    defer testing.allocator.free(infos);
    try testing.expectEqualDeep(&[_]Info{
        .{ .session = a.number, .key = key, .mode = .shared, .is_waiting = false },
        .{ .session = b.number, .key = key, .mode = .exclusive, .is_waiting = true },
        .{ .session = c.number, .key = key, .mode = .shared, .is_waiting = true },
    }, infos);

    a.giveBackAll(test_io);
    try testing.expect(try second.await(test_io));
    try testing.expect(c.wait != null);
    try testing.expect(b.giveBack(test_io, key, .exclusive));
    try testing.expect(try third.await(test_io));
    try testing.expect(try d.take(test_io, key, .shared, .session, no_wait));
}

test "a wait ends in time" {
    var sample: Sample = undefined;
    try sample.init();
    defer sample.deinit();
    const a, const b, _, _ = sample.sessions;
    const key: Key = .ofNumber(1);
    try testing.expect(try a.take(test_io, key, .exclusive, .session, no_wait));
    const timeout: Io.Timeout = .{
        .duration = .{ .raw = .fromMilliseconds(5), .clock = .awake },
    };
    try testing.expectError(error.Timeout, b.take(test_io, key, .shared, .session, timeout));
    try testing.expectEqual(null, b.wait);
    var waiting = try sample.begin(1, key, .shared);
    try testing.expectError(error.Canceled, waiting.cancel(test_io));
    try testing.expectEqual(null, b.wait);
}

test "a circle of sessions that wait for each other is an error" {
    var sample: Sample = undefined;
    try sample.init();
    defer sample.deinit();
    const a, const b, const c, _ = sample.sessions;
    const keys = [_]Key{ .ofNumber(0), .ofNumber(1), .ofNumber(2) };
    for (sample.sessions[0..3], keys) |session, key| {
        try testing.expect(try session.take(test_io, key, .exclusive, .session, no_wait));
    }
    var first = try sample.begin(0, keys[1], .exclusive);
    var second = try sample.begin(1, keys[2], .shared);
    const last = c.take(test_io, keys[0], .exclusive, .session, .none);
    try testing.expectError(error.DeadlockDetected, last);
    c.giveBackAll(test_io);
    try testing.expect(try second.await(test_io));
    b.giveBackAll(test_io);
    try testing.expect(try first.await(test_io));

    // Both have a shared lock, and each waits for the other one to give it back.
    a.giveBackAll(test_io);
    for ([_]*Session{ a, b }) |session| {
        try testing.expect(try session.take(test_io, keys[0], .shared, .session, no_wait));
    }
    first = try sample.begin(0, keys[0], .exclusive);
    const other = b.take(test_io, keys[0], .exclusive, .session, .none);
    try testing.expectError(error.DeadlockDetected, other);
    try testing.expect(b.giveBack(test_io, keys[0], .shared));
    try testing.expect(try first.await(test_io));
}

test "sessions that count with a lock lose nothing" {
    const Worker = struct {
        fn run(locks: *Locks, count: *u64) !void {
            const session = try locks.join(test_io, testing.allocator);
            defer session.leave(test_io);
            for (0..500) |i| {
                const key: Key = .ofNumber(42);
                const keeping: Keeping = if (i % 2 == 0) .session else .transaction;
                try testing.expect(try session.take(test_io, key, .exclusive, keeping, .none));
                count.* += 1;
                if (i % 2 == 0) {
                    try testing.expect(session.giveBack(test_io, key, .exclusive));
                } else session.giveBackTo(test_io, 0);
            }
        }
    };
    var locks: Locks = .{};
    var count: u64 = 0;
    var workers: [4]Io.Future(anyerror!void) = undefined;
    for (&workers) |*worker| {
        const run: fn (*Locks, *u64) anyerror!void = Worker.run;
        worker.* = try test_io.concurrent(run, .{ &locks, &count });
    }
    for (&workers) |*worker| try worker.await(test_io);
    try testing.expectEqual(2000, count);
    try testing.expectEqual(null, locks.sessions.first);
}

test "running out of memory takes no lock" {
    const run = struct {
        fn run(gpa: Allocator) !void {
            var locks: Locks = .{};
            const session = try locks.join(test_io, gpa);
            defer session.leave(test_io);
            for (0..20) |i| {
                _ = try session.take(test_io, .ofNumber(@intCast(i)), .shared, .transaction, null);
                _ = try session.take(test_io, .ofPair(0, @intCast(i)), .exclusive, .session, null);
            }
            gpa.free(try locks.list(test_io, gpa));
            session.giveBackTo(test_io, 0);
            try testing.expectEqual(20, session.held.count());
        }
    }.run;
    try testing.checkAllAllocationFailures(testing.allocator, run, .{});
}

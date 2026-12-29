//! LISTEN and NOTIFY: how a session tells others that something has happened.
//!
//! The sessions of a database share `Channels`, and each has a `Listener`. A transaction collects
//! what it sends, and which channels its session begins and ends to listen to. All of that counts
//! from the commit on, and is gone if the transaction is taken back.
//!
//! What is sent goes to the end of one queue, in the order of the commits. Each session that
//! listens has its place there. It reads on when it is between two transactions, so that a
//! notification never says less than the tables that the session sees. What everybody has read is
//! freed.
//!
//! Thread-safety: the queue and what a `Listener` listens to are behind the mutex of the
//! `Channels`. The functions of a `Listener` are for the thread of its session, but for the two
//! that say otherwise.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const assert = std.debug.assert;

/// How much can wait for the sessions that listen. One that stays in a transaction for long holds
/// all of it back.
pub const queue_size_max = 64 << 20;

/// A name that is longer cannot be written in LISTEN.
pub const name_len_max = 63;
pub const payload_len_max = 7999;

/// One that was sent. All sessions that listen share it.
const Notification = struct {
    next: ?*Notification = null,
    /// The number of the session that has sent it.
    session: u32,
    channel_len: u32,
    /// The channel and the payload.
    text: []const u8,
    /// How many listeners have to read this one next.
    reader_count: u32 = 0,

    fn create(gpa: Allocator, own: Received) Allocator.Error!*Notification {
        const self = try gpa.create(Notification);
        errdefer gpa.destroy(self);
        self.* = .{
            .session = own.session,
            .channel_len = @intCast(own.channel.len),
            .text = try std.mem.concat(gpa, u8, &.{ own.channel, own.payload }),
        };
        return self;
    }

    fn destroy(self: *Notification, gpa: Allocator) void {
        gpa.free(self.text);
        gpa.destroy(self);
    }

    fn channel(self: *const Notification) []const u8 {
        return self.text[0..self.channel_len];
    }

    fn payload(self: *const Notification) []const u8 {
        return self.text[self.channel_len..];
    }

    fn size(self: *const Notification) usize {
        return @sizeOf(Notification) + self.text.len;
    }

    /// To find another one that says the same.
    const Same = struct {
        pub fn hash(_: Same, one: *Notification) u64 {
            var hasher: std.hash.Wyhash = .init(one.channel_len);
            hasher.update(one.text);
            return hasher.final();
        }

        pub fn eql(_: Same, a: *Notification, b: *Notification) bool {
            return a.channel_len == b.channel_len and std.mem.eql(u8, a.text, b.text);
        }
    };
};

/// What a listener gets.
pub const Received = struct {
    /// `pg_backend_pid()` of the session that has sent it. It can be the one that gets it.
    session: u32,
    channel: []const u8,
    payload: []const u8,
};

pub const Channels = struct {
    mutex: Io.Mutex = .init,
    /// Whoever sends something has it from before the commit until it is in the queue, so that the
    /// queue has the order of the commits.
    order: Io.Mutex = .init,
    /// The sessions that listen to something.
    listeners: std.DoublyLinkedList = .{},
    first: ?*Notification = null,
    last: ?*Notification = null,
    /// How many bytes the queue has.
    size: usize = 0,

    /// How full the queue is, from 0 to 1.
    pub fn usage(self: *Channels, io: Io) f64 {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const size: f64 = @floatFromInt(self.size);
        return size / queue_size_max;
    }

    /// Puts something at the end of the queue, for those who want it.
    fn send(self: *Channels, io: Io, gpa: Allocator, one: *Notification) void {
        assert(one.next == null and one.reader_count == 0);
        var is_wanted = false;
        var next = self.listeners.first;
        while (next) |node| : (next = node.next) {
            const listener: *Listener = @alignCast(@fieldParentPtr("node", node));
            if (!listener.names.contains(one.channel())) continue;
            is_wanted = true;
            if (listener.place != null) continue;
            listener.place = one;
            one.reader_count += 1;
            listener.changed.signal(io);
        }
        if (!is_wanted) return one.destroy(gpa);
        if (self.last) |last| last.next = one else self.first = one;
        self.last = one;
        self.size += one.size();
    }

    /// Frees what nobody has to read any more.
    fn trim(self: *Channels, gpa: Allocator) void {
        while (self.first) |one| {
            if (one.reader_count > 0) return;
            self.first = one.next;
            if (self.first == null) self.last = null;
            self.size -= one.size();
            one.destroy(gpa);
        }
        assert(self.size == 0);
    }
};

/// What a session has to do with the channels.
pub const Listener = struct {
    channels: *Channels,
    gpa: Allocator,
    /// For what all sessions share.
    shared_gpa: Allocator,
    /// The number of the session.
    session: u32,
    /// In `Channels.listeners`, as long as there are `names`.
    node: std.DoublyLinkedList.Node = .{},
    /// The channels that it listens to.
    names: std.StringArrayHashMapUnmanaged(void) = .empty,
    /// What it has to read next.
    place: ?*Notification = null,
    state: State = .working,
    /// Something has come for a session that rests, or `state` is not `sending` any more.
    changed: Io.Condition = .init,

    // What the transaction has done.
    steps: std.ArrayList(Step) = .empty,
    sent: std.ArrayList(*Notification) = .empty,
    seen: std.HashMapUnmanaged(*Notification, void, Notification.Same, 80) = .empty,
    sent_size: usize = 0,
    has_order: bool = false,

    /// What the thread of the session does, for another one that gives the client what comes.
    const State = enum {
        working,
        /// It waits for the client, between two transactions.
        resting,
        /// The other thread is writing to the client.
        sending,
    };

    const Step = union(enum) {
        listen: []const u8,
        unlisten: []const u8,
        unlisten_all,

        fn free(self: Step, gpa: Allocator) void {
            switch (self) {
                .listen, .unlisten => |name| gpa.free(name),
                .unlisten_all => {},
            }
        }
    };

    /// A place in what the transaction has done.
    pub const Mark = struct { steps: usize, sent: usize };

    pub const SendError = Allocator.Error || error{QueueFull};

    /// The session has to leave with `leave`, before the end of `channels`.
    pub fn create(
        channels: *Channels,
        gpa: Allocator,
        shared_gpa: Allocator,
        session: u32,
    ) Allocator.Error!*Listener {
        const self = try gpa.create(Listener);
        self.* = .{
            .channels = channels,
            .gpa = gpa,
            .shared_gpa = shared_gpa,
            .session = session,
        };
        return self;
    }

    pub fn leave(self: *Listener, io: Io) void {
        self.rollback(io);
        {
            self.channels.mutex.lockUncancelable(io);
            defer self.channels.mutex.unlock(io);
            assert(self.state != .sending);
            if (self.isListening()) self.leaveQueue();
            self.forgetNames();
        }
        self.names.deinit(self.gpa);
        self.steps.deinit(self.gpa);
        self.sent.deinit(self.gpa);
        self.seen.deinit(self.gpa);
        self.gpa.destroy(self);
    }

    // ── What a transaction does ──

    pub fn listen(self: *Listener, io: Io, name: []const u8) Allocator.Error!void {
        try self.steps.ensureUnusedCapacity(self.gpa, 1);
        {
            // The commit cannot fail.
            self.channels.mutex.lockUncancelable(io);
            defer self.channels.mutex.unlock(io);
            try self.names.ensureUnusedCapacity(self.gpa, self.steps.items.len + 1);
        }
        self.steps.appendAssumeCapacity(.{ .listen = try self.gpa.dupe(u8, name) });
    }

    /// Without a name, it listens to nothing any more.
    pub fn unlisten(self: *Listener, name: ?[]const u8) Allocator.Error!void {
        try self.steps.ensureUnusedCapacity(self.gpa, 1);
        const step: Step =
            if (name) |own| .{ .unlisten = try self.gpa.dupe(u8, own) } else .unlisten_all;
        self.steps.appendAssumeCapacity(step);
    }

    /// Whoever listens gets a notification once, however often the transaction sends it.
    pub fn send(
        self: *Listener,
        io: Io,
        channel: []const u8,
        payload: []const u8,
    ) SendError!void {
        assert(channel.len > 0 and channel.len <= name_len_max);
        assert(payload.len <= payload_len_max);
        try self.sent.ensureUnusedCapacity(self.gpa, 1);
        try self.seen.ensureUnusedCapacity(self.gpa, 1);
        const own: Received = .{ .session = self.session, .channel = channel, .payload = payload };
        const one: *Notification = try .create(self.shared_gpa, own);
        errdefer one.destroy(self.shared_gpa);
        if (self.seen.contains(one)) return one.destroy(self.shared_gpa);
        if (self.sent_size + one.size() > self.freeSize(io)) return error.QueueFull;
        self.seen.putAssumeCapacity(one, {});
        self.sent.appendAssumeCapacity(one);
        self.sent_size += one.size();
    }

    fn freeSize(self: *Listener, io: Io) usize {
        self.channels.mutex.lockUncancelable(io);
        defer self.channels.mutex.unlock(io);
        return queue_size_max -| self.channels.size;
    }

    pub fn mark(self: *const Listener) Mark {
        return .{ .steps = self.steps.items.len, .sent = self.sent.items.len };
    }

    /// Takes back what the transaction has done since a mark.
    pub fn rollbackTo(self: *Listener, place: Mark) void {
        while (self.steps.items.len > place.steps) self.steps.pop().?.free(self.gpa);
        while (self.sent.items.len > place.sent) {
            const one = self.sent.pop().?;
            assert(self.seen.remove(one));
            self.sent_size -= one.size();
            one.destroy(self.shared_gpa);
        }
    }

    pub fn rollback(self: *Listener, io: Io) void {
        self.rollbackTo(.{ .steps = 0, .sent = 0 });
        self.leaveOrder(io);
    }

    /// The transaction is about to commit what it has changed. After this comes `commit` or
    /// `rollback`.
    pub fn prepare(self: *Listener, io: Io) void {
        if (self.sent.items.len == 0 or self.has_order) return;
        self.channels.order.lockUncancelable(io);
        self.has_order = true;
    }

    fn leaveOrder(self: *Listener, io: Io) void {
        if (self.has_order) self.channels.order.unlock(io);
        self.has_order = false;
    }

    /// Everybody sees now what the transaction has changed.
    pub fn commit(self: *Listener, io: Io) void {
        if (self.steps.items.len == 0 and self.sent.items.len == 0) return;
        self.prepare(io);
        defer self.leaveOrder(io);
        self.channels.mutex.lockUncancelable(io);
        defer self.channels.mutex.unlock(io);
        self.takeSteps();
        for (self.sent.items) |one| self.channels.send(io, self.shared_gpa, one);
        self.sent.clearRetainingCapacity();
        self.seen.clearRetainingCapacity();
        self.sent_size = 0;
    }

    /// The session begins and ends to listen.
    fn takeSteps(self: *Listener) void {
        const has_listened = self.isListening();
        for (self.steps.items) |step| switch (step) {
            .listen => |name| {
                if (self.names.getOrPutAssumeCapacity(name).found_existing) self.gpa.free(name);
            },
            .unlisten => |name| {
                if (self.names.fetchOrderedRemove(name)) |old| self.gpa.free(old.key);
                self.gpa.free(name);
            },
            .unlisten_all => self.forgetNames(),
        };
        self.steps.clearRetainingCapacity();
        if (self.isListening() == has_listened) return;
        if (has_listened) self.leaveQueue() else self.channels.listeners.append(&self.node);
    }

    fn forgetNames(self: *Listener) void {
        for (self.names.keys()) |name| self.gpa.free(name);
        self.names.clearRetainingCapacity();
    }

    fn leaveQueue(self: *Listener) void {
        self.channels.listeners.remove(&self.node);
        self.moveTo(null);
    }

    fn moveTo(self: *Listener, place: ?*Notification) void {
        if (place) |next| next.reader_count += 1;
        if (self.place) |old| old.reader_count -= 1;
        self.place = place;
        self.channels.trim(self.shared_gpa);
    }

    // ── What comes ──

    /// The next one that has come, or null. The session is between two transactions.
    pub fn take(self: *Listener, io: Io, arena: Allocator) Allocator.Error!?Received {
        self.channels.mutex.lockUncancelable(io);
        defer self.channels.mutex.unlock(io);
        while (self.place) |one| {
            // It may have come before the session listened to its channel, or just before the end.
            const received: ?Received = if (self.names.contains(one.channel())) .{
                .session = one.session,
                .channel = try arena.dupe(u8, one.channel()),
                .payload = try arena.dupe(u8, one.payload()),
            } else null;
            self.moveTo(one.next);
            if (received) |own| return own;
        }
        return null;
    }

    /// Whether something may have come before `timeout`.
    pub fn wait(self: *Listener, io: Io, timeout: Io.Timeout) Io.Cancelable!bool {
        const deadline = timeout.toDeadline(io);
        self.channels.mutex.lockUncancelable(io);
        defer self.channels.mutex.unlock(io);
        while (self.place == null) {
            self.changed.waitTimeout(io, &self.channels.mutex, deadline) catch |err| switch (err) {
                error.Timeout => return self.place != null,
                error.Canceled => return error.Canceled,
            };
        }
        return true;
    }

    /// The channels that the session listens to. The caller owns the result, but not the names.
    pub fn list(self: *Listener, arena: Allocator) Allocator.Error![]const []const u8 {
        return arena.dupe([]const u8, self.names.keys()); // Nobody else changes them.
    }

    pub fn isListening(self: *const Listener) bool {
        return self.names.count() > 0; // Nobody else changes them.
    }

    // ── For a thread that gives the client what comes while the session rests ──

    /// The session waits for its client, and has no transaction.
    pub fn rest(self: *Listener, io: Io) void {
        self.channels.mutex.lockUncancelable(io);
        defer self.channels.mutex.unlock(io);
        assert(self.state == .working);
        self.state = .resting;
        if (self.place != null) self.changed.signal(io);
    }

    /// The session goes on. Nobody else writes to the client from now on.
    pub fn work(self: *Listener, io: Io) void {
        self.channels.mutex.lockUncancelable(io);
        defer self.channels.mutex.unlock(io);
        while (self.state == .sending) self.changed.waitUncancelable(io, &self.channels.mutex);
        self.state = .working;
    }

    /// Waits until something has come while the session rests. It cannot go on before `endSending`.
    /// For the other thread.
    pub fn beginSending(self: *Listener, io: Io) Io.Cancelable!void {
        try self.channels.mutex.lock(io);
        defer self.channels.mutex.unlock(io);
        while (self.state != .resting or self.place == null) {
            try self.changed.wait(io, &self.channels.mutex);
        }
        self.state = .sending;
    }

    /// For the other thread.
    pub fn endSending(self: *Listener, io: Io) void {
        self.channels.mutex.lockUncancelable(io);
        defer self.channels.mutex.unlock(io);
        assert(self.state == .sending);
        self.state = .resting;
        self.changed.broadcast(io);
    }
};

// ── Tests ──

const testing = std.testing;

/// Sessions that listen and send, one thread for all of them.
const Group = struct {
    channels: Channels = .{},
    listeners: [3]*Listener,

    fn init(self: *Group) !void {
        self.channels = .{};
        for (&self.listeners, 1..) |*listener, number| {
            const gpa = testing.allocator;
            listener.* = try .create(&self.channels, gpa, gpa, @intCast(number));
        }
    }

    fn deinit(self: *Group) void {
        for (self.listeners) |listener| listener.leave(testing.io);
        assert(self.channels.first == null and self.channels.size == 0);
        assert(self.channels.listeners.first == null);
    }

    fn expectHeard(self: *Group, number: usize, payloads: []const []const u8) !void {
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        const listener = self.listeners[number];
        for (payloads) |payload| {
            const received = try listener.take(testing.io, arena.allocator());
            try testing.expectEqualStrings(payload, received.?.payload);
        }
        try testing.expectEqual(null, try listener.take(testing.io, arena.allocator()));
    }
};

test "a session hears what comes after its LISTEN, once" {
    const io = testing.io;
    var group: Group = undefined;
    try group.init();
    defer group.deinit();
    const a, const b, const c = group.listeners;
    try a.send(io, "x", "nobody listens");
    a.commit(io);
    try testing.expectEqual(0, group.channels.size);
    try b.listen(io, "x");
    try b.listen(io, "x");
    try a.send(io, "x", "b does not listen yet");
    a.commit(io);
    b.commit(io);
    try c.listen(io, "y");
    try c.listen(io, "x");
    try c.unlisten("y");
    c.commit(io);
    try a.send(io, "x", "1");
    try a.send(io, "y", "1");
    try a.send(io, "x", "2");
    try a.send(io, "x", "1");
    try group.expectHeard(1, &.{});
    a.commit(io);
    try group.expectHeard(1, &.{ "1", "2" });
    try testing.expect(group.channels.size > 0); // The other one has not read them.
    try b.send(io, "x", "3");
    b.commit(io);
    try group.expectHeard(1, &.{"3"});
    try group.expectHeard(2, &.{ "1", "2", "3" });
    try testing.expectEqual(0, group.channels.size);
    try a.send(io, "x", "4");
    a.commit(io);
    try b.unlisten(null);
    b.commit(io);
    try group.expectHeard(1, &.{});
}

test "nothing is left of what was taken back" {
    const io = testing.io;
    var group: Group = undefined;
    try group.init();
    defer group.deinit();
    const a, const b, _ = group.listeners;
    try b.listen(io, "x");
    b.commit(io);
    try a.send(io, "x", "1");
    const place = a.mark();
    try a.send(io, "x", "1");
    try a.send(io, "x", "2");
    try a.listen(io, "x");
    a.rollbackTo(place);
    try a.send(io, "x", "2");
    try a.send(io, "x", "3");
    a.prepare(io);
    a.commit(io);
    try group.expectHeard(0, &.{});
    try group.expectHeard(1, &.{ "1", "2", "3" });
    try a.send(io, "x", "4");
    try a.unlisten("x");
    a.prepare(io);
    a.rollback(io);
    try group.expectHeard(1, &.{});
    // The next one is not held back by it.
    try b.send(io, "x", "5");
    b.prepare(io);
    b.commit(io);
    try group.expectHeard(1, &.{"5"});
}

test "a queue that nobody reads is full some time" {
    const io = testing.io;
    var group: Group = undefined;
    try group.init();
    defer group.deinit();
    const a, const b, const c = group.listeners;
    try b.listen(io, "x");
    b.commit(io);
    var payload: [payload_len_max]u8 = @splat('x');
    var count: u32 = 0;
    while (count < queue_size_max / payload_len_max) : (count += 1) {
        std.mem.writeInt(u32, payload[0..4], count, .little);
        a.send(io, "x", &payload) catch |err| {
            try testing.expectEqual(error.QueueFull, err);
            break;
        };
        if (count % 1000 == 0) a.commit(io);
    } else return error.TestUnexpectedResult;
    a.commit(io);
    try testing.expectError(error.QueueFull, c.send(io, "y", &payload));
    try testing.expect(group.channels.usage(io) > 0.99);
    try b.unlisten("x");
    b.commit(io);
    try testing.expectEqual(0, group.channels.usage(io));
    try c.send(io, "y", &payload);
}

test "another thread gets what comes while the session rests" {
    const io = testing.io;
    var group: Group = undefined;
    try group.init();
    defer group.deinit();
    const a, const b, _ = group.listeners;
    try b.listen(io, "x");
    b.commit(io);

    const Other = struct {
        count: usize = 0,

        fn run(self: *@This(), listener: *Listener) !void {
            var arena: std.heap.ArenaAllocator = .init(testing.allocator);
            defer arena.deinit();
            while (true) {
                try listener.beginSending(testing.io);
                defer listener.endSending(testing.io);
                while (try listener.take(testing.io, arena.allocator())) |_| self.count += 1;
            }
        }
    };
    var other: Other = .{};
    var future = try io.concurrent(Other.run, .{ &other, b });
    defer if (future.cancel(io)) |_| {} else |err| assert(err == error.Canceled);

    var expected: usize = 0;
    for (0..200) |number| {
        if (number % 3 == 0) b.rest(io);
        var buffer: [8]u8 = undefined;
        try a.send(io, "x", try std.fmt.bufPrint(&buffer, "{d}", .{number}));
        a.commit(io);
        if (number % 3 == 0) {
            if (number % 2 == 0) io.sleep(.fromMilliseconds(1), .awake) catch {};
            b.work(io);
        }
        // It does nothing while the session works.
        const count = other.count;
        io.sleep(.fromMicroseconds(50), .awake) catch {};
        try testing.expectEqual(count, other.count);
        expected += 1;
    }
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var left: usize = 0;
    while (try b.take(io, arena.allocator())) |_| left += 1;
    try testing.expectEqual(expected, other.count + left);
    try testing.expect(other.count > 0);
}

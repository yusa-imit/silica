//! LISTEN and NOTIFY in statements. `src/tx/notification.zig` has the tests of the queue, and
//! `tests/server/clients.py` those of the server.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;
const Io = std.Io;

const Session = @import("answer_test.zig").Session;

/// Sessions of a database, which hear of each other.
const Sessions = struct {
    all: [3]Session,

    fn init(statements: []const []const u8) !Sessions {
        var first: Session = try .init(statements);
        errdefer first.deinit();
        var second: Session = .{ .db = try first.db.openSession(testing.allocator, .{}) };
        errdefer second.deinit();
        const third: Session = .{ .db = try first.db.openSession(testing.allocator, .{}) };
        return .{ .all = .{ first, second, third } };
    }

    fn deinit(self: *Sessions) void {
        for (0..self.all.len) |number| self.all[self.all.len - 1 - number].deinit();
    }

    /// What a session has heard since the last time, as `channel payload`.
    fn heard(self: *Sessions, arena: Allocator, number: usize) ![]const []const u8 {
        var texts: std.ArrayList([]const u8) = .empty;
        while (try self.all[number].db.takeNotification(arena)) |own| {
            const text = try std.fmt.allocPrint(arena, "{s} {s}", .{ own.channel, own.payload });
            try texts.append(arena, text);
        }
        return texts.items;
    }

    fn expectHeard(self: *Sessions, number: usize, expected: []const []const u8) !void {
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        const texts = try self.heard(arena.allocator(), number);
        try testing.expectEqual(expected.len, texts.len);
        for (expected, texts) |wanted, text| try testing.expectEqualStrings(wanted, text);
    }
};

test "NOTIFY tells those who listen, with the commit" {
    var sessions: Sessions = try .init(&.{"CREATE TABLE t (id INTEGER PRIMARY KEY)"});
    defer sessions.deinit();
    const a, const b, const c = .{ &sessions.all[0], &sessions.all[1], &sessions.all[2] };
    try b.run("LISTEN jobs");
    try c.run("LISTEN \"Jobs\"");
    try c.run("LISTEN jobs");
    try a.run("NOTIFY jobs");
    try a.run("NOTIFY \"Jobs\", 'it''s here'");
    try sessions.expectHeard(0, &.{});
    try sessions.expectHeard(1, &.{"jobs "});
    try sessions.expectHeard(2, &.{ "jobs ", "Jobs it's here" });
    // A session hears itself.
    try b.expect("SELECT pg_notify('jobs', id::text) FROM generate_series(1, 3) AS s(id)", ";;");
    try sessions.expectHeard(1, &.{ "jobs 1", "jobs 2", "jobs 3" });
    try sessions.expectHeard(2, &.{ "jobs 1", "jobs 2", "jobs 3" });

    try a.run("BEGIN");
    try a.run("NOTIFY jobs, 'later'");
    try a.run("INSERT INTO t VALUES (1)");
    try sessions.expectHeard(1, &.{});
    try b.run("BEGIN");
    try a.run("COMMIT");
    try sessions.expectHeard(1, &.{}); // It would hear of rows that it does not see.
    try b.run("COMMIT");
    try sessions.expectHeard(1, &.{"jobs later"});
    try b.expect("SELECT id FROM t", "1");
}

test "what a failed statement or a savepoint takes back tells nobody" {
    var sessions: Sessions = try .init(&.{
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "CREATE FUNCTION tell() RETURNS trigger LANGUAGE plpgsql AS " ++
            "$$ BEGIN PERFORM pg_notify('t', NEW.id::text); RETURN NEW; END $$",
        "CREATE TRIGGER told AFTER INSERT ON t FOR EACH ROW EXECUTE FUNCTION tell()",
        "LISTEN t",
    });
    defer sessions.deinit();
    const a, const b = .{ &sessions.all[0], &sessions.all[1] };
    try b.run("INSERT INTO t VALUES (1), (2)");
    try sessions.expectHeard(0, &.{ "t 1", "t 2" });
    try b.expectError(error.UniqueConstraintViolation, "INSERT INTO t VALUES (3), (1)");
    try b.expectError(error.DivisionByZero, "SELECT pg_notify('t', 'x'), 1 / (id - 2) FROM t");
    try sessions.expectHeard(0, &.{});
    try b.run("BEGIN");
    try b.run("INSERT INTO t VALUES (4)");
    try b.expectError(error.UniqueConstraintViolation, "INSERT INTO t VALUES (5), (1)");
    try b.run("SAVEPOINT s");
    try b.run("INSERT INTO t VALUES (6)");
    try b.run("LISTEN other");
    try b.run("ROLLBACK TO s");
    try b.run("DO $$ BEGIN NOTIFY t, 'block'; PERFORM 1 / 0; " ++
        "EXCEPTION WHEN division_by_zero THEN NOTIFY t, 'handler'; END $$");
    try b.run("COMMIT");
    try sessions.expectHeard(0, &.{ "t 4", "t handler" });
    try b.expect("SELECT count(*) FROM pg_listening_channels()", "0");
    try b.run("BEGIN");
    try b.run("NOTIFY t, 'gone'");
    try b.run("ROLLBACK");
    try sessions.expectHeard(0, &.{});
    try a.run("DISCARD ALL");
    try b.run("NOTIFY t, 'too late'");
    try sessions.expectHeard(0, &.{});
}

test "waiting for a notification" {
    var sessions: Sessions = try .init(&.{"LISTEN x"});
    defer sessions.deinit();
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a, const b = .{ &sessions.all[0], &sessions.all[1] };
    const short: Io.Timeout =
        .{ .duration = .{ .raw = .fromMilliseconds(1), .clock = .awake } };
    try testing.expectEqual(null, try a.db.awaitNotification(arena.allocator(), short));

    const Other = struct {
        fn send(session: *Session) !void {
            try testing.io.sleep(.fromMilliseconds(5), .awake);
            try session.run("NOTIFY y, 'not this one'");
            try session.run("NOTIFY x, 'this one'");
        }
    };
    var future = try testing.io.concurrent(Other.send, .{b});
    const received = (try a.db.awaitNotification(arena.allocator(), .none)).?;
    try future.await(testing.io);
    try testing.expectEqualStrings("this one", received.payload);
    try testing.expectEqual(b.db.advisory_locks.number, received.session);
    try a.run("BEGIN");
    const failed = a.db.awaitNotification(arena.allocator(), .none);
    try testing.expectError(error.TransactionInProgress, failed);
}

/// What sessions have to hear, in the simplest way to say it.
const Model = struct {
    const Name = enum { x, y, z };
    const Names = std.EnumSet(Name);
    const Sent = struct { name: Name, payload: u32 };
    const One = struct {
        names: Names = .empty,
        /// What it has not read. It looks only then which channels are its own ones.
        heard: std.ArrayList(Sent) = .empty,
        is_open: bool = false,
        // Of the transaction, and the savepoint in it.
        next_names: Names = .empty,
        sent: std.ArrayList(Sent) = .empty,
        kept: ?struct { names: Names, sent: usize } = null,
    };

    arena: Allocator,
    sessions: [3]One = @splat(.{}),

    fn send(self: *Model, one: *One, sent: Sent) !void {
        for (one.sent.items) |other| if (std.meta.eql(other, sent)) return;
        try one.sent.append(self.arena, sent);
    }

    fn commit(self: *Model, one: *One) !void {
        one.names = one.next_names;
        if (one.names.eql(.empty)) one.heard.clearRetainingCapacity();
        for (one.sent.items) |sent| {
            const is_wanted = for (&self.sessions) |*other| {
                if (other.names.contains(sent.name)) break true;
            } else false;
            if (!is_wanted) continue;
            for (&self.sessions) |*other| {
                const is_behind = other.heard.items.len > 0;
                if (!is_behind and !other.names.contains(sent.name)) continue;
                try other.heard.append(self.arena, sent);
            }
        }
        self.end(one);
    }

    fn end(_: *Model, one: *One) void {
        one.next_names = one.names;
        one.sent.clearRetainingCapacity();
        one.kept = null;
        one.is_open = false;
    }
};

const Step = enum { listen, unlisten, unlisten_all, notify, call, begin, end, keep, back, read };

fn runStep(sessions: *Sessions, model: *Model, random: std.Random, number: usize) !void {
    const session = &sessions.all[number];
    const one = &model.sessions[number];
    const name = random.enumValue(Model.Name);
    const payload = random.uintLessThan(u32, 4);
    var buffer: [64]u8 = undefined;
    const weights = [_]u32{ 3, 1, 1, 5, 5, 2, 3, 1, 1, 3 };
    switch (@as(Step, @fromBackingInt(@as(u4, @intCast(random.weightedIndex(u32, &weights)))))) {
        .listen => {
            try session.run(try std.fmt.bufPrint(&buffer, "LISTEN {t}", .{name}));
            one.next_names.insert(name);
        },
        .unlisten => {
            try session.run(try std.fmt.bufPrint(&buffer, "UNLISTEN {t}", .{name}));
            one.next_names.remove(name);
        },
        .unlisten_all => {
            try session.run("UNLISTEN *");
            one.next_names = .empty;
        },
        .notify, .call => |step| {
            const args = .{ name, payload };
            if (step == .notify)
                try session.run(try std.fmt.bufPrint(&buffer, "NOTIFY {t}, '{d}'", args))
            else
                try session.expect(
                    try std.fmt.bufPrint(&buffer, "SELECT pg_notify('{t}', '{d}')", args),
                    "",
                );
            try model.send(one, .{ .name = name, .payload = payload });
        },
        .begin => {
            if (one.is_open) return;
            try session.run("BEGIN");
            one.is_open = true;
            return;
        },
        .end => {
            if (!one.is_open) return;
            const is_commit = random.uintLessThan(u32, 4) > 0;
            try session.run(if (is_commit) "COMMIT" else "ROLLBACK");
            return if (is_commit) model.commit(one) else model.end(one);
        },
        .keep => {
            if (!one.is_open) return;
            try session.run("SAVEPOINT s");
            one.kept = .{ .names = one.next_names, .sent = one.sent.items.len };
            return;
        },
        .back => {
            const kept = one.kept orelse return;
            try session.run("ROLLBACK TO s");
            one.next_names = kept.names;
            one.sent.shrinkRetainingCapacity(kept.sent);
            return;
        },
        .read => {
            if (one.is_open) return sessions.expectHeard(number, &.{});
            return compareHeard(sessions, one, number);
        },
    }
    if (!one.is_open) try model.commit(one);
}

fn compareHeard(sessions: *Sessions, one: *Model.One, number: usize) !void {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const texts = try sessions.heard(arena.allocator(), number);
    var place: usize = 0;
    for (one.heard.items) |sent| {
        if (!one.names.contains(sent.name)) continue;
        var buffer: [16]u8 = undefined;
        const text = try std.fmt.bufPrint(&buffer, "{t} {d}", .{ sent.name, sent.payload });
        try testing.expectEqualStrings(text, texts[place]);
        place += 1;
    }
    try testing.expectEqual(place, texts.len);
    one.heard.clearRetainingCapacity();
}

test "sessions hear what they have to in any order of statements" {
    for (0..40) |seed| {
        errdefer std.debug.print("seed {d}\n", .{seed});
        var prng: std.Random.DefaultPrng = .init(seed);
        const random = prng.random();
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena.deinit();
        var sessions: Sessions = try .init(&.{});
        defer sessions.deinit();
        var model: Model = .{ .arena = arena.allocator() };
        for (0..150) |_| {
            const number = random.uintLessThan(usize, sessions.all.len);
            try runStep(&sessions, &model, random, number);
        }
    }
}

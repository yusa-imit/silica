//! Sessions that commit while another commit is on its way to the disk: one sync is for all that
//! wait for it, and nobody is told of anything that a power cut can still take back.

const std = @import("std");
const Session = @import("answer_test.zig").Session;
const Io = std.Io;
const Thread = std.Thread;
const real = std.testing.io;
const allocator = std.testing.allocator;

/// What the syncs of files do. Global, for `Io` has no place for it.
const Disk = struct {
    /// Syncs wait until this is false.
    var is_held: std.atomic.Value(bool) = .init(false);
    var is_failing: std.atomic.Value(bool) = .init(false);
    var syncs: std.atomic.Value(u32) = .init(0);
    var vtable: Io.VTable = undefined;

    fn io() Io {
        vtable = real.vtable.*;
        vtable.fileSync = sync;
        return .{ .userdata = real.userdata, .vtable = &vtable };
    }

    fn sync(userdata: ?*anyopaque, file: Io.File) Io.File.SyncError!void {
        _ = syncs.fetchAdd(1, .monotonic);
        while (is_held.load(.acquire)) pause(1);
        if (is_failing.load(.acquire)) return error.InputOutput;
        return real.vtable.fileSync(userdata, file);
    }
};

fn pause(milliseconds: u32) void {
    real.sleep(.fromMilliseconds(milliseconds), .awake) catch {};
}

/// A session with a thread of its own for one statement at a time.
const Client = struct {
    session: Session,
    thread: ?Thread = null,
    is_answered: std.atomic.Value(bool) = .init(true),
    failure: ?anyerror = null,

    fn send(self: *Client, sql: []const u8) !void {
        self.is_answered.store(false, .release);
        self.thread = try .spawn(.{}, work, .{ self, sql });
    }

    fn work(self: *Client, sql: []const u8) void {
        self.failure = if (self.session.run(sql)) |_| null else |err| err;
        self.is_answered.store(true, .release);
    }

    /// The answer to what was sent last.
    fn answer(self: *Client) !void {
        self.thread.?.join();
        self.thread = null;
        if (self.failure) |err| return err;
    }
};

const Clients = struct {
    tmp: std.testing.TmpDir,
    all: [6]Client,

    fn init(self: *Clients, statements: []const []const u8) !void {
        Disk.is_held.store(false, .release);
        Disk.is_failing.store(false, .release);
        self.tmp = std.testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        const directory = try self.tmp.dir.realPathFileAlloc(real, ".", allocator);
        defer allocator.free(directory);
        const path = try std.fs.path.join(allocator, &.{ directory, "test.db" });
        defer allocator.free(path);
        var opened: usize = 0;
        errdefer for (self.all[0..opened]) |*client| client.session.db.close();
        for (&self.all) |*client| {
            client.* = .{ .session = .{ .db = try .open(Disk.io(), allocator, path, .{
                .exclusive = false,
                .lock_timeout_ms = 60_000,
            }) } };
            opened += 1;
            if (opened == 1) for (statements) |sql| try client.session.run(sql);
        }
    }

    fn deinit(self: *Clients) void {
        Disk.is_held.store(false, .release);
        Disk.is_failing.store(false, .release);
        for (&self.all) |*client| if (client.thread) |thread| thread.join();
        for (&self.all) |*client| client.session.db.close();
        self.tmp.cleanup();
    }

    /// Until so many commits are in the log, and wait for the disk.
    fn awaitCommits(self: *Clients, count: u32) !void {
        const store = self.all[0].session.db.pages.backing.store;
        for (0..5_000) |_| {
            store.mutex.lockUncancelable(real);
            const finishing = store.finishing;
            store.mutex.unlock(real);
            if (finishing >= count) return;
            pause(1);
        }
        return error.TimedOut;
    }

    /// What was sent has no answer, and not only because its thread has not begun.
    fn expectSilence(client: *Client) !void {
        for (0..30) |_| {
            pause(1);
            try std.testing.expect(!client.is_answered.load(.acquire));
        }
    }

    /// Lets everybody who waits for the disk go on.
    fn release(is_failing: bool) void {
        Disk.is_failing.store(is_failing, .release);
        Disk.is_held.store(false, .release);
    }
};

test "one sync is for all commits that wait for the disk" {
    var clients: Clients = undefined;
    try clients.init(&.{"CREATE TABLE t (id INTEGER PRIMARY KEY)"});
    defer clients.deinit();
    const a, const others = .{ &clients.all[0], clients.all[1..5] };
    const reader = &clients.all[5].session;

    Disk.is_held.store(true, .release);
    try a.send("INSERT INTO t VALUES (0)");
    try clients.awaitCommits(1);
    const before = Disk.syncs.load(.monotonic);
    const statements = [_][]const u8{
        "INSERT INTO t VALUES (1)",
        "INSERT INTO t VALUES (2)",
        "INSERT INTO t VALUES (3)",
        "INSERT INTO t VALUES (4)",
    };
    for (others, statements) |*client, sql| try client.send(sql);
    try clients.awaitCommits(1 + others.len);
    // Nobody reads what can still go, and nobody who only reads waits for it.
    try reader.expect("SELECT count(*) FROM t", "0");

    Clients.release(false);
    try a.answer();
    for (others) |*client| try client.answer();
    try reader.expect("SELECT count(*), max(id) FROM t", "5|4");
    try std.testing.expect(Disk.syncs.load(.monotonic) - before <= 2);
}

test "a transaction is told nothing before the commit that it builds on is on the disk" {
    var clients: Clients = undefined;
    try clients.init(&.{ "CREATE TABLE t (id INTEGER PRIMARY KEY)", "INSERT INTO t VALUES (0)" });
    defer clients.deinit();
    const a, const b = .{ &clients.all[0], &clients.all[1] };

    // Whether it has worked, how many rows there are, and what is wrong can all come from `a`.
    const cases = [_]struct { []const u8, ?anyerror }{
        .{ "INSERT INTO t VALUES (100)", null },
        .{ "UPDATE t SET id = id + 1000 WHERE id > 100", null },
        .{ "INSERT INTO t SELECT max(id) FROM t", error.UniqueConstraintViolation },
        .{ "SELECT * FROM t FOR UPDATE", null },
    };
    for (cases, 1..) |case, id| {
        const sql, const failure = case;
        errdefer std.log.err("{s}", .{sql});
        var buffer: [64]u8 = undefined;
        const insert = try std.fmt.bufPrint(&buffer, "INSERT INTO t VALUES ({d})", .{id});
        try b.session.run("BEGIN");
        Disk.is_held.store(true, .release);
        try a.send(insert);
        try clients.awaitCommits(1);
        try b.session.expect("SELECT count(*) FROM t WHERE id < 100", rowCount(id));
        try b.send(sql);
        try Clients.expectSilence(b);
        Clients.release(false);
        try a.answer();
        if (failure) |err| {
            try std.testing.expectError(err, b.answer());
        } else try b.answer();
        try b.session.run("ROLLBACK");
    }
}

fn rowCount(count: usize) []const u8 {
    return &.{std.fmt.digitToChar(@intCast(count), .lower)};
}

test "a sync that fails takes back all commits that wait for it, and the next one works" {
    var clients: Clients = undefined;
    try clients.init(&.{ "CREATE TABLE t (id INTEGER PRIMARY KEY)", "INSERT INTO t VALUES (0)" });
    defer clients.deinit();
    const a, const b = .{ &clients.all[0], &clients.all[1] };
    const c = &clients.all[2];
    for (0..3) |_| {
        // The first one that writes after a failure begins a new log, which takes a sync.
        try c.session.run("UPDATE t SET id = 0");
        Disk.is_held.store(true, .release);
        try a.send("INSERT INTO t VALUES (1)");
        try clients.awaitCommits(1);
        try b.send("INSERT INTO t VALUES (2)");
        try clients.awaitCommits(2);
        // The row that is in its way is one that goes.
        try c.send("INSERT INTO t VALUES (2)");
        try Clients.expectSilence(c);
        Clients.release(true);
        for ([_]*Client{ a, b, c }) |client| {
            try std.testing.expectError(error.StorageError, client.answer());
        }
        Disk.is_failing.store(false, .release);
        try c.session.expect("SELECT id FROM t", "0");
    }
    for ([_]*Client{ c, b, a }, [_][]const u8{ "2", "3", "4" }) |client, count| {
        try client.session.run("INSERT INTO t SELECT max(id) + 1 FROM t");
        try a.session.expect("SELECT count(*) FROM t", count);
    }
}

test "a transaction with REPEATABLE READ can write what it has read beside others that commit" {
    var clients: Clients = undefined;
    try clients.init(&.{ "CREATE TABLE t (n INTEGER)", "INSERT INTO t VALUES (0)" });
    defer clients.deinit();
    const a, const b = .{ &clients.all[0], &clients.all[1] };

    Disk.is_held.store(true, .release);
    try a.send("UPDATE t SET n = n + 1");
    try clients.awaitCommits(1);
    // Without the commit of `a` it could not write, and it may not read that yet.
    try b.send("BEGIN ISOLATION LEVEL REPEATABLE READ");
    try Clients.expectSilence(b);
    Clients.release(false);
    try a.answer();
    try b.answer();
    try b.session.expect("SELECT n FROM t", "1");
    try b.session.run("UPDATE t SET n = n + 1");
    try b.session.run("COMMIT");
    try a.session.expect("SELECT n FROM t", "2");
}

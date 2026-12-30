//! What clients do while servers are stopped (`failures.zig`). Each task goes wrong in a way of its
//! own if a commit is lost, made twice, or made by halves, or if a client reads something old.

const std = @import("std");
const Client = client_mod.Client;
const Cluster = cluster_mod.Cluster;
const Node = cluster_mod.Node;
const Reply = client_mod.Reply;
const client_mod = @import("client.zig");
const cluster_mod = @import("cluster.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const nodes_count = cluster_mod.nodes_count;
const nowMs = cluster_mod.nowMs;
const patience_ms = cluster_mod.patience_ms;

const accounts_count = 20;
const balance_first = 100;
const bulk_count = 3000;

/// It can run more than once, as everything that goes through `Worker.insist`.
const schema =
    \\CREATE TABLE IF NOT EXISTS counter (id INTEGER PRIMARY KEY, n BIGINT);
    \\INSERT INTO counter VALUES (1, 0), (2, 0) ON CONFLICT DO NOTHING;
    \\CREATE TABLE IF NOT EXISTS list (id BIGINT PRIMARY KEY, filler TEXT);
    \\CREATE TABLE IF NOT EXISTS queue (id BIGINT PRIMARY KEY, filler TEXT);
    \\CREATE TABLE IF NOT EXISTS account (id INTEGER PRIMARY KEY, balance BIGINT);
    \\CREATE INDEX IF NOT EXISTS account_balance ON account (balance);
    \\CREATE TABLE IF NOT EXISTS big (id INTEGER PRIMARY KEY, filler TEXT);
    \\CREATE TABLE IF NOT EXISTS bulk (id INTEGER PRIMARY KEY, filler TEXT, n INTEGER);
    \\INSERT INTO bulk SELECT g, repeat(md5(g::text), 30), 0 FROM generate_series(1, 3000) g
    \\    ON CONFLICT DO NOTHING;
;

/// What came of a query.
pub const Outcome = union(enum) {
    done: Reply,
    /// The server has refused it, so nothing has happened.
    refused,
    /// The connection has ended, or no reply has come, or the server does not know either. It may
    /// or may not have happened, or happen some time later.
    unknown,
};

/// One client with its own connection, which goes from server to server until one takes its
/// changes.
pub const Worker = struct {
    cluster: *Cluster,
    client: ?Client = null,
    at: usize,
    arena_state: std.heap.ArenaAllocator,
    /// The SQLSTATE of an error that is no surprise.
    excused: []const u8 = "",
    /// How long it waits for a reply at least.
    patience_min_ms: u32 = 0,

    pub fn init(cluster: *Cluster, number: usize) Worker {
        return .{
            .cluster = cluster,
            .at = number % nodes_count,
            .arena_state = .init(cluster.gpa),
        };
    }

    pub fn deinit(self: *Worker) void {
        self.leave();
        self.arena_state.deinit();
    }

    fn leave(self: *Worker) void {
        if (self.client) |*client| client.close();
        self.client = null;
        self.at = (self.at + 1) % nodes_count;
    }

    /// The reply is valid until the next call.
    fn run(self: *Worker, sql: []const u8) !Outcome {
        _ = self.arena_state.reset(.retain_capacity);
        const io = self.cluster.io;
        const node = &self.cluster.nodes[self.at];
        if (node.number == self.cluster.avoided.load(.monotonic)) {
            self.leave();
            return .refused;
        }
        if (self.client == null) {
            const timeout_ms = @max(self.cluster.reply_timeout_ms, self.patience_min_ms);
            self.client = Client.open(self.cluster.gpa, io, node.port, timeout_ms) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                try io.sleep(.fromMilliseconds(5), .awake);
                self.leave();
                return .refused;
            };
        }
        if (self.client.?.is_standby) {
            self.leave();
            try io.sleep(.fromMilliseconds(5), .awake);
            return .refused;
        }
        return self.exchange(&self.client.?, sql) catch |err| switch (err) {
            error.Canceled, error.OutOfMemory, error.InvalidReply, error.WrongReply => return err,
            else => {
                self.leave();
                return .unknown;
            },
        };
    }

    fn exchange(self: *Worker, client: *Client, sql: []const u8) !Outcome {
        const reply = try client.ask(self.arena_state.allocator(), sql);
        const failure = reply.failure orelse {
            _ = self.cluster.done_count.fetchAdd(1, .monotonic);
            const is_change = !std.mem.startsWith(u8, sql, "SELECT");
            if (is_change) _ = self.cluster.changes_count.fetchAdd(1, .monotonic);
            return .{ .done = reply };
        };
        // It has waited too long for the transaction of another client.
        if (std.mem.eql(u8, failure.sqlstate, "55P03")) return .refused;
        if (std.mem.eql(u8, failure.sqlstate, self.excused)) return .refused;
        self.leave();
        try self.cluster.io.sleep(.fromMilliseconds(5), .awake);
        for ([_][]const u8{ "25006", "40001", "57P01" }) |code| {
            if (std.mem.eql(u8, failure.sqlstate, code)) return .refused;
        }
        if (std.mem.eql(u8, failure.sqlstate, "08007")) return .unknown;
        const start = sql[0..@min(sql.len, 200)];
        std.debug.print("{s}: {s} {s}\n", .{ start, failure.sqlstate, failure.message });
        return error.WrongReply;
    }

    fn goesOn(self: *Worker) bool {
        return !self.cluster.stopping.load(.monotonic);
    }

    /// Run a query until it is done, though that may do it more than once: the reply to the first
    /// time can come too late.
    pub fn insist(self: *Worker, sql: []const u8) !Reply {
        const start_ms = nowMs(self.cluster.io);
        while (nowMs(self.cluster.io) - start_ms < patience_ms) {
            switch (try self.run(sql)) {
                .done => |reply| return reply,
                .refused, .unknown => {},
            }
        }
        return error.NoProgress;
    }
};

/// Numbers that the clients have been given, each of which must be given once.
const Numbers = struct {
    io: Io,
    gpa: Allocator,
    mutex: Io.Mutex = .init,
    set: std.AutoHashMapUnmanaged(i64, void) = .empty,
    /// The highest number that anyone has seen.
    max: i64 = 0,
    unknown_count: u64 = 0,

    fn deinit(self: *Numbers) void {
        self.set.deinit(self.gpa);
    }

    fn give(self: *Numbers, number: i64) !void {
        try self.mutex.lock(self.io);
        defer self.mutex.unlock(self.io);
        const entry = try self.set.getOrPut(self.gpa, number);
        if (entry.found_existing) return error.GivenTwice;
        self.max = @max(self.max, number);
    }

    fn see(self: *Numbers, number: i64) !void {
        try self.mutex.lock(self.io);
        defer self.mutex.unlock(self.io);
        self.max = @max(self.max, number);
    }

    fn highest(self: *Numbers) !i64 {
        try self.mutex.lock(self.io);
        defer self.mutex.unlock(self.io);
        return self.max;
    }

    fn noteUnknown(self: *Numbers) !void {
        try self.mutex.lock(self.io);
        defer self.mutex.unlock(self.io);
        self.unknown_count += 1;
    }
};

pub const Work = struct {
    cluster: *Cluster,
    counted: Numbers,
    pushed: Numbers,
    taken: Numbers,

    pub fn init(cluster: *Cluster) Work {
        const numbers: Numbers = .{ .io = cluster.io, .gpa = cluster.gpa };
        return .{ .cluster = cluster, .counted = numbers, .pushed = numbers, .taken = numbers };
    }

    pub fn deinit(self: *Work) void {
        for ([_]*Numbers{ &self.counted, &self.pushed, &self.taken }) |numbers| numbers.deinit();
    }

    /// Makes the tables. Nothing goes wrong yet.
    pub fn prepare(self: *Work) !void {
        var worker: Worker = .init(self.cluster, 0);
        defer worker.deinit();
        _ = try worker.insist(schema);
        for (0..accounts_count) |id| {
            var buffer: [128]u8 = undefined;
            _ = try worker.insist(try std.fmt.bufPrint(
                &buffer,
                "INSERT INTO account VALUES ({d}, {d}) ON CONFLICT DO NOTHING",
                .{ id, balance_first },
            ));
        }
    }

    /// Whoever counts gets a number that nobody has had, higher than all that were known before.
    /// Whoever reads sees no less than was known before, and what is seen once is there for good.
    fn count(self: *Work, worker: *Worker) !void {
        const numbers = &self.counted;
        while (worker.goesOn()) {
            const known = try numbers.highest();
            switch (try worker.run("UPDATE counter SET n = n + 1 WHERE id = 1 RETURNING n")) {
                .done => |reply| {
                    const number = try reply.number(0, 0);
                    if (number <= known) return error.CountedBackwards;
                    try numbers.give(number);
                },
                .refused => {},
                .unknown => try numbers.noteUnknown(),
            }
            const known_then = try numbers.highest();
            const outcome = try worker.run(count_query);
            if (outcome == .done) try self.checkCount(&outcome.done, known_then);
        }
    }

    const count_query = "SELECT n, pg_is_in_recovery() FROM counter WHERE id = 1";

    /// Only a server that says that it leads must know everything.
    fn checkCount(self: *Work, reply: *const Reply, known: i64) !void {
        if (reply.rows.len != 1) return error.RowLost;
        const is_standby = std.mem.eql(u8, reply.rows[0][1].?, "t");
        const number = try reply.number(0, 0);
        if (number < known and !is_standby) return error.OldValueRead;
        try self.counted.see(number);
    }

    /// Asks all servers for the number again and again, without waiting for the replies. So one that
    /// has been frozen finds new questions when it goes on, and must not answer them with what it
    /// knew before.
    fn read(self: *Work, worker: *Worker) !void {
        const gpa = worker.cluster.gpa;
        var lines: [nodes_count]Line = @splat(.{});
        defer for (&lines) |*line| line.close(gpa);
        while (worker.goesOn()) {
            for (&lines, &worker.cluster.nodes) |*line, *node| {
                line.ask(self, node) catch |err| switch (err) {
                    error.Canceled, error.OutOfMemory => return err,
                    else => line.close(gpa),
                };
                line.hear(self) catch |err| switch (err) {
                    error.Canceled, error.OutOfMemory, error.OldValueRead => return err,
                    error.WentBack => return err,
                    error.Timeout => {},
                    else => line.close(gpa),
                };
            }
            // Not so many that it takes long to answer them all
            try worker.cluster.io.sleep(.fromMilliseconds(20), .awake);
        }
    }

    /// Two tables always change together. A server that does not lead shows no half of it either.
    fn pair(self: *Work, worker: *Worker) !void {
        var turn: u32 = 0;
        while (worker.goesOn()) : (turn += 1) {
            _ = if (turn % 2 == 0) try worker.run(
                "UPDATE counter SET n = n + 1 WHERE id = 2;" ++
                    "INSERT INTO list SELECT n, 'x' FROM counter WHERE id = 2",
            ) else outcome: {
                const first = try worker.run("BEGIN; UPDATE counter SET n = n + 1 WHERE id = 2");
                if (first != .done) break :outcome first;
                break :outcome try worker.run(
                    "INSERT INTO list SELECT n, repeat('y', 300) FROM counter WHERE id = 2; COMMIT",
                );
            };
            try self.checkPair(worker, turn);
        }
    }

    fn checkPair(self: *Work, worker: *Worker, turn: u32) !void {
        const cluster = self.cluster;
        const node = &cluster.nodes[turn % nodes_count];
        const timeout_ms = cluster.reply_timeout_ms;
        var client = Client.open(cluster.gpa, cluster.io, node.port, timeout_ms) catch |err|
            return if (err == error.Canceled) error.Canceled;
        defer client.close();
        const query = "SELECT (SELECT n FROM counter WHERE id = 2), (SELECT count(*) FROM list), " ++
            "(SELECT max(id) FROM list)";
        const reply = client.ask(worker.arena_state.allocator(), query) catch |err|
            return if (err == error.Canceled) error.Canceled;
        // There are no tables yet, or it has just lost the lead.
        if (reply.failure != null) return;
        const number = try reply.number(0, 0);
        if (number != try reply.number(0, 1)) return error.HalfDone;
        if (number > 0 and number != try reply.number(0, 2)) return error.HalfDone;
    }

    /// Moves money. All of it is always there, in the table and in its index.
    fn move(self: *Work, worker: *Worker) !void {
        _ = self;
        var prng = std.Random.DefaultPrng.init(worker.at);
        const random = prng.random();
        while (worker.goesOn()) {
            const from = random.uintLessThan(u32, accounts_count);
            const to = (from + random.intRangeLessThan(u32, 1, accounts_count)) % accounts_count;
            const amount = random.uintLessThan(u32, 10);
            var buffer: [512]u8 = undefined;
            const end = if (random.uintLessThan(u32, 4) == 0) "ROLLBACK" else "COMMIT";
            _ = try worker.run(try std.fmt.bufPrint(
                &buffer,
                "BEGIN; UPDATE account SET balance = balance - {d} WHERE id = {d};" ++
                    "UPDATE account SET balance = balance + {d} WHERE id = {d}; {s}",
                .{ amount, from, amount, to, end },
            ));
            const outcome = try worker.run("SELECT sum(balance), count(*) FROM account");
            if (outcome != .done) continue;
            const reply = &outcome.done;
            if (try reply.number(0, 0) != accounts_count * balance_first) return error.MoneyLost;
            if (try reply.number(0, 1) != accounts_count) return error.RowLost;
        }
    }

    fn push(self: *Work, worker: *Worker) !void {
        var next: i64 = 1;
        while (worker.goesOn()) : (next += 1) {
            var buffer: [128]u8 = undefined;
            // Now and then a row that needs pages of its own
            const len: u32 = if (@mod(next, 10) == 0) 20_000 else 10;
            const sql = try std.fmt.bufPrint(
                &buffer,
                "INSERT INTO queue VALUES ({d}, repeat('z', {d}))",
                .{ next, len },
            );
            switch (try worker.run(sql)) {
                .done => try self.pushed.give(next),
                .refused => {},
                .unknown => try self.pushed.noteUnknown(),
            }
            try worker.cluster.io.sleep(.fromMilliseconds(3), .awake);
        }
    }

    /// Takes the first one that `push` has left.
    fn take(self: *Work, worker: *Worker) !void {
        const sql = "DELETE FROM queue WHERE id = (SELECT min(id) FROM queue) RETURNING id";
        while (worker.goesOn()) {
            switch (try worker.run(sql)) {
                .done => |reply| if (reply.rows.len > 0) {
                    try self.taken.give(try reply.number(0, 0));
                } else try worker.cluster.io.sleep(.fromMilliseconds(5), .awake),
                .refused => {},
                .unknown => try self.taken.noteUnknown(),
            }
        }
    }

    /// Changes more in one transaction than one record of the log can have. All servers have all of
    /// it or nothing.
    fn load(self: *Work, worker: *Worker) !void {
        _ = self;
        const cluster = worker.cluster;
        var turn: u32 = 0;
        while (worker.goesOn()) : (turn += 1) {
            _ = try worker.run(
                "UPDATE bulk SET n = n + 1, filler = repeat(md5((id * (n + 1))::text), 30)",
            );
            const query = "SELECT count(*), min(n), max(n) FROM bulk";
            const outcome = try worker.run(query);
            if (outcome == .done) try checkBulk(&outcome.done);
            const node = &cluster.nodes[turn % nodes_count];
            const timeout_ms = cluster.reply_timeout_ms;
            var client = Client.open(cluster.gpa, cluster.io, node.port, timeout_ms) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                continue;
            };
            defer client.close();
            const reply = client.ask(worker.arena_state.allocator(), query) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                continue;
            };
            if (reply.failure == null) try checkBulk(&reply);
            // Not so often that the others hardly get to do anything
            try cluster.io.sleep(.fromMilliseconds(200), .awake);
        }
    }

    fn checkBulk(reply: *const Reply) !void {
        const rows_count = try reply.number(0, 0);
        if (rows_count == 0) return; // A server that has just come does not have them yet.
        if (rows_count != bulk_count) return error.HalfDone;
        if (try reply.number(0, 1) != try reply.number(0, 2)) return error.HalfDone;
    }

    /// Tables come and go, and their pages are used again.
    fn define(self: *Work, worker: *Worker) !void {
        _ = self;
        // There is no table if nobody knows what became of the statements before.
        worker.excused = "42P01";
        while (worker.goesOn()) {
            _ = try worker.run("CREATE TABLE IF NOT EXISTS passing (id INTEGER PRIMARY KEY, t TEXT)");
            const rows = "INSERT INTO passing VALUES (1, repeat('p', 9000)), (2, 'q') " ++
                "ON CONFLICT DO NOTHING";
            const outcome = try worker.run(rows);
            if (outcome == .done) {
                _ = try worker.run("DROP TABLE IF EXISTS passing");
            }
            try worker.cluster.io.sleep(.fromMilliseconds(30), .awake);
        }
    }

    /// All that is known in the end.
    pub fn check(self: *Work, worker: *Worker) !void {
        const total = try (try worker.insist(count_query)).number(0, 0);
        const counted = &self.counted;
        if (total < counted.max) return error.CountLost;
        if (total > counted.set.count() + counted.unknown_count) return error.CountedTooMuch;
        if (total < counted.set.count()) return error.CountLost;
        const left = try worker.insist("SELECT id FROM queue");
        try checkMoved(&left, &self.pushed, &self.taken);
    }

    /// Whatever went in is still there or has come out once.
    fn checkMoved(left: *const Reply, in: *Numbers, out: *Numbers) !void {
        var lost_count = in.set.count();
        var strange_count: u64 = 0;
        for (0..left.rows.len) |index| {
            const number = try left.number(index, 0);
            if (out.set.contains(number)) return error.OutAndStillThere;
            if (in.set.contains(number)) lost_count -= 1 else strange_count += 1;
        }
        var numbers = out.set.keyIterator();
        while (numbers.next()) |number| {
            if (in.set.contains(number.*)) lost_count -= 1 else strange_count += 1;
        }
        if (strange_count > in.unknown_count) return error.NobodyPutItIn;
        if (lost_count > out.unknown_count) return error.Lost;
    }

    /// Writes so much that the others have dropped what a server lacks that stays away.
    pub fn fill(cluster: *Cluster, bytes_count: usize) !void {
        var worker: Worker = .init(cluster, 0);
        defer worker.deinit();
        // A busy machine needs longer for one of these than for what the others ask.
        worker.patience_min_ms = 3000;
        // Most of what one transaction can change with the smallest log
        const row_len = 800 * 1024;
        const sql = try cluster.gpa.alloc(u8, row_len + 256);
        defer cluster.gpa.free(sql);
        const filler = try cluster.gpa.alloc(u8, row_len);
        defer cluster.gpa.free(filler);
        for (0..bytes_count / row_len) |number| {
            // Not the same as before, for only what differs goes into the log
            var prng = std.Random.DefaultPrng.init(number);
            for (filler) |*byte| byte.* = prng.random().intRangeAtMost(u8, 'a', 'z');
            _ = try worker.insist(try std.fmt.bufPrint(
                sql,
                "INSERT INTO big VALUES ({d}, '{s}') " ++
                    "ON CONFLICT (id) DO UPDATE SET filler = excluded.filler",
                .{ number % 10, filler },
            ));
        }
    }
};

/// Questions to one server that may still have no reply.
const Line = struct {
    client: ?Client = null,
    /// What was known when each of them was asked.
    known: std.ArrayList(i64) = .empty,
    /// What this connection has heard last.
    seen: i64 = 0,

    fn close(self: *Line, gpa: Allocator) void {
        if (self.client) |*client| client.close();
        self.known.deinit(gpa);
        self.* = .{};
    }

    fn ask(self: *Line, work: *Work, node: *const Node) !void {
        const cluster = work.cluster;
        if (self.client == null) {
            const timeout_ms = cluster.reply_timeout_ms;
            self.client = try .open(cluster.gpa, cluster.io, node.port, timeout_ms);
            self.client.?.timeout = .{ .duration = .{
                .raw = .fromMilliseconds(1),
                .clock = .awake,
            } };
        }
        try self.known.append(cluster.gpa, try work.counted.highest());
        try self.client.?.send(Work.count_query);
    }

    fn hear(self: *Line, work: *Work) !void {
        const client = &(self.client orelse return);
        var arena_state: std.heap.ArenaAllocator = .init(work.cluster.gpa);
        defer arena_state.deinit();
        while (self.known.items.len > 0) {
            const reply = try client.receive(arena_state.allocator());
            const known = self.known.orderedRemove(0);
            if (reply.failure != null) return error.Refused;
            try work.checkCount(&reply, known);
            // One that does not lead is behind, but it does not go back.
            const number = try reply.number(0, 0);
            if (number < self.seen) return error.WentBack;
            self.seen = number;
        }
    }
};

const Task = *const fn (*Work, *Worker) anyerror!void;
pub const tasks_all = [_]Task{
    Work.count, Work.count, Work.pair,   Work.pair, Work.read,
    Work.count, Work.move,  Work.push,   Work.take, Work.take,
    Work.read,  Work.move,  Work.define, Work.load,
};

pub fn runTask(task: Task, work: *Work, number: usize) anyerror!void {
    var worker: Worker = .init(work.cluster, number);
    defer worker.deinit();
    task(work, &worker) catch |err| {
        if (err != error.Canceled) {
            std.debug.print("client {d}: {t}\n", .{ number, err });
            work.cluster.stopping.store(true, .monotonic);
        }
        return err;
    };
}

const tables = [_][]const u8{ "counter", "list", "queue", "account", "big", "bulk" };

/// All rows of a server, the same text for the same rows.
pub fn describe(cluster: *Cluster, arena: Allocator, node: *const Node) ![]const u8 {
    var client = try Client.open(cluster.gpa, cluster.io, node.port, patience_ms);
    defer client.close();
    var text: Io.Writer.Allocating = .init(arena);
    for (tables) |table| {
        const sql = try std.fmt.allocPrint(arena, "SELECT * FROM {s} ORDER BY id", .{table});
        const reply = try client.ask(arena, sql);
        if (reply.failure) |failure| {
            std.debug.print("{s}: {s}\n", .{ sql, failure.message });
            return error.WrongReply;
        }
        try text.writer.print("{s} {d}\n", .{ table, reply.rows.len });
        for (reply.rows) |row| {
            const hash = std.hash.XxHash64.hash(0, row[1].?);
            try text.writer.print("{s} {x}\n", .{ row[0].?, hash });
        }
    }
    return text.written();
}

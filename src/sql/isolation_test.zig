//! Several threads change and read the same rows at once, in each isolation level. What each level
//! promises has to be true for everybody who looks in between, whatever the order was.
//!
//! `session_test.zig` has the same promises one after the other, in an order that a test decides.

const std = @import("std");
const Database = @import("engine.zig").Database;
const Session = @import("answer_test.zig").Session;
const allocator = std.testing.allocator;
const io = std.testing.io;

const Level = enum {
    read_committed,
    repeatable_read,
    serializable,

    fn begin(level: Level) []const u8 {
        return switch (level) {
            .read_committed => "BEGIN ISOLATION LEVEL READ COMMITTED",
            .repeatable_read => "BEGIN ISOLATION LEVEL REPEATABLE READ",
            .serializable => "BEGIN ISOLATION LEVEL SERIALIZABLE",
        };
    }
};

const Work = *const fn (*Worker) anyerror!void;

/// A thread with a session of its own.
const Worker = struct {
    db: Database,
    level: Level,
    /// Which of the workers it is, from 1 on.
    number: u32,
    prng: std.Random.DefaultPrng,
    /// How many transactions it had to begin again.
    refused_count: u32 = 0,
    outcome: anyerror!void = {},

    /// Runs `step` in transactions until one of them is committed.
    fn transact(self: *Worker, step: Work) !void {
        while (true) {
            self.tryOnce(step) catch |err| switch (err) {
                error.SerializationFailure => {
                    self.refused_count += 1;
                    try self.run("ROLLBACK", .{});
                    continue;
                },
                else => return err,
            };
            return;
        }
    }

    fn tryOnce(self: *Worker, step: Work) !void {
        try self.run("{s}", .{self.level.begin()});
        try step(self);
        try self.run("COMMIT", .{});
    }

    fn run(self: *Worker, comptime format: []const u8, args: anytype) !void {
        var buffer: [256]u8 = undefined;
        var result = try self.db.exec(try std.fmt.bufPrint(&buffer, format, args));
        result.close(allocator);
    }

    /// The one number that a query gives.
    fn read(self: *Worker, comptime format: []const u8, args: anytype) !i64 {
        var buffer: [256]u8 = undefined;
        var result = try self.db.exec(try std.fmt.bufPrint(&buffer, format, args));
        defer result.close(allocator);
        var row = try result.rows.?.next() orelse return error.NoRows;
        defer row.deinit();
        return row.values[0].integer;
    }
};

/// Runs each of the works in two threads, all at the same time.
fn runAll(
    first: *Session,
    level: Level,
    comptime works: []const Work,
) !void {
    var workers: [2 * works.len]Worker = undefined;
    var open_count: usize = 0;
    defer for (workers[0..open_count]) |*worker| worker.db.close();
    for (&workers, 1..) |*worker, number| {
        worker.* = .{
            .db = try first.db.openSession(allocator, .{ .lock_timeout_ms = 60_000 }),
            .level = level,
            .number = @intCast(number),
            .prng = .init(number),
        };
        open_count += 1;
    }
    var threads: [workers.len]std.Thread = undefined;
    var thread_count: usize = 0;
    {
        defer for (threads[0..thread_count]) |thread| thread.join();
        inline for (0..workers.len) |index| {
            const Body = struct {
                fn run(worker: *Worker) void {
                    worker.outcome = works[index % works.len](worker);
                }
            };
            threads[index] = try std.Thread.spawn(.{}, Body.run, .{&workers[index]});
            thread_count += 1;
        }
    }
    for (&workers) |*worker| try worker.outcome;
}

const accounts = struct {
    const count = 5;
    const rounds = 40;

    /// Moves money from one account to another one.
    fn change(worker: *Worker) !void {
        for (0..rounds) |_| {
            // READ COMMITTED does not keep what was read, so the new value has to come from the
            // UPDATE itself. The other levels refuse to lose what somebody else has written.
            try worker.transact(if (worker.level == .read_committed) &move else &readAndMove);
        }
    }

    fn move(worker: *Worker) !void {
        const from, const to, const amount = pick(worker);
        try worker.run(
            "UPDATE accounts SET balance = balance - {d}, moves = moves + 1 WHERE id = {d}",
            .{ amount, from },
        );
        try worker.run(
            "UPDATE accounts SET balance = balance + {d} WHERE id = {d}",
            .{ amount, to },
        );
    }

    fn readAndMove(worker: *Worker) !void {
        const from, const to, const amount = pick(worker);
        const old_from = try worker.read("SELECT balance FROM accounts WHERE id = {d}", .{from});
        const old_to = try worker.read("SELECT balance FROM accounts WHERE id = {d}", .{to});
        const moves = try worker.read("SELECT moves FROM accounts WHERE id = {d}", .{from});
        try std.Thread.yield();
        try worker.run(
            "UPDATE accounts SET balance = {d}, moves = {d} WHERE id = {d}",
            .{ old_from - amount, moves + 1, from },
        );
        try worker.run(
            "UPDATE accounts SET balance = {d} WHERE id = {d}",
            .{ old_to + amount, to },
        );
    }

    fn pick(worker: *Worker) struct { u32, u32, i64 } {
        const random = worker.prng.random();
        const from = random.intRangeAtMost(u32, 1, count);
        const to = from % count + 1;
        return .{ from, to, random.intRangeAtMost(i64, 1, 50) };
    }

    /// Reads the sum of all accounts twice in a transaction.
    fn watch(worker: *Worker) !void {
        for (0..rounds) |_| try worker.transact(readTwice);
    }

    fn readTwice(worker: *Worker) !void {
        const moves = try worker.read("SELECT sum(moves) FROM accounts", .{});
        const balance = try worker.read("SELECT sum(balance) FROM accounts", .{});
        try std.testing.expectEqual(500, balance);
        try std.Thread.yield();
        const later = try worker.read("SELECT sum(moves) FROM accounts", .{});
        if (worker.level == .read_committed) return std.testing.expect(moves <= later);
        try std.testing.expectEqual(moves, later);
    }
};

test "money that several threads move is neither lost nor made" {
    for (std.enums.values(Level)) |level| {
        var session: Session = try .init(&.{
            "CREATE TABLE accounts (id INTEGER PRIMARY KEY, balance INTEGER, moves INTEGER)",
            "INSERT INTO accounts SELECT n, 100, 0 FROM generate_series(1, 5) AS s(n)",
        });
        defer session.deinit();
        try runAll(&session, level, &.{ accounts.change, accounts.watch });
        try session.expect("SELECT sum(balance), sum(moves) FROM accounts", "500|80");
    }
}

const doctors = struct {
    /// A doctor goes only if another one stays, and comes back after that.
    fn takeTurns(worker: *Worker) !void {
        for (0..60) |_| try worker.transact(decide);
    }

    fn decide(worker: *Worker) !void {
        const on_call = try worker.read("SELECT count(*) FROM doctors WHERE is_on_call", .{});
        try std.testing.expect(on_call > 0);
        const is_on_call = try worker.read(
            "SELECT count(*) FROM doctors WHERE is_on_call AND id = {d}",
            .{worker.number},
        ) == 1;
        try std.Thread.yield();
        if (is_on_call and on_call == 1) return;
        try worker.run(
            "UPDATE doctors SET is_on_call = {} WHERE id = {d}",
            .{ !is_on_call, worker.number },
        );
    }
};

test "one doctor stays on call, though each changes only their own row" {
    for ([_]Level{ .repeatable_read, .serializable }) |level| {
        var session: Session = try .init(&.{
            "CREATE TABLE doctors (id INTEGER PRIMARY KEY, is_on_call BOOLEAN)",
            "INSERT INTO doctors VALUES (1, true), (2, true)",
        });
        defer session.deinit();
        try runAll(&session, level, &.{doctors.takeTurns});
        try session.expect("SELECT count(*) > 0 FROM doctors WHERE is_on_call", "t");
    }
}

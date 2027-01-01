//! Tests of a database that two servers have (`storage/quorum.zig`), without the servers: what one
//! commits, the other one gets at once, and now and then the other one leads.

const std = @import("std");
const strata = @import("strata");
const engine = @import("engine.zig");
const quorum_mod = @import("../storage/quorum.zig");
const storage_mod = @import("../storage/storage.zig");

const AstArena = @import("ast.zig").AstArena;
const Database = engine.Database;
const Io = std.Io;
const Quorum = quorum_mod.Quorum;
const Storage = storage_mod.Storage;
const Allocator = std.mem.Allocator;
const Transaction = strata.store.Transaction;
const gpa = std.testing.allocator;
const io = std.testing.io;

const Pair = struct {
    members: [2]Member,
    leader: usize = 0,
    term: u64 = 1,
    /// What the next commit comes to instead.
    failure: ?Quorum.Error = null,
    /// The leader loses the lead right after its next commit.
    steps_down: bool = false,
    /// So many more times the leader hears that it leads, and then another one does.
    looks_left: ?usize = null,
    /// How often the leader has asked whether it still leads.
    questions_count: usize = 0,

    const Member = struct {
        pair: *Pair,
        index: usize,
        /// Of a session that nobody uses, so that the storage stays open.
        first: Database,
        session: Database,

        fn other(self: *Member) *Member {
            return &self.pair.members[1 - self.index];
        }
    };

    fn open(self: *Pair) !void {
        self.* = .{ .members = undefined };
        for (&self.members, 0..) |*member, index| {
            member.pair = self;
            member.index = index;
            member.first = try Database.open(io, gpa, ":memory:", .{});
            member.first.storage.quorum = .{ .context = member, .vtable = &.{
                .leads = leads,
                .awaitNewest = awaitNewest,
                .begin = begin,
                .commit = commit,
                .look = look,
            } };
            member.session = try member.first.openSession(gpa, .{});
        }
    }

    fn close(self: *Pair) void {
        for (&self.members) |*member| {
            member.session.close();
            member.first.close();
        }
    }

    /// The other one leads from now on.
    fn turn(self: *Pair) void {
        self.leader = 1 - self.leader;
        self.term += 1;
        for (&self.members) |*member| member.session.pages.expects_newest = false;
    }

    fn run(self: *Pair, index: usize, sql: []const u8) !void {
        var result = try self.members[index].session.execSQL(sql);
        result.close(gpa);
    }

    fn number(self: *Pair, index: usize, sql: []const u8) !i64 {
        var result = try self.members[index].session.execSQL(sql);
        defer result.close(gpa);
        var row = (try result.rows.?.next()).?;
        defer row.deinit();
        return row.values[0].integer;
    }

    /// The only value, or "" without a row. The caller owns it.
    fn text(self: *Pair, allocator: Allocator, index: usize, sql: []const u8) ![]u8 {
        var result = try self.members[index].session.execSQL(sql);
        defer result.close(gpa);
        var row = try result.rows.?.next() orelse return allocator.dupe(u8, "");
        defer row.deinit();
        return allocator.dupe(u8, row.values[0].text);
    }

    /// The leader loses the lead at every moment of `sql` at which it looks, and then not at all.
    fn expectToldOfLead(self: *Pair, sql: []const u8) !void {
        for (0..10_000) |looks_count| {
            const leader = self.leader;
            self.looks_left = looks_count;
            const outcome = self.runAll(leader, sql);
            const has_lost = self.looks_left == null;
            self.looks_left = null;
            if (!has_lost) return outcome;
            if (outcome) |_| {
                std.debug.print("{s}: taken after {d}\n", .{ sql, looks_count });
                return error.TestUnexpectedResult;
            } else |err| switch (err) {
                error.NotLeader, error.ReadOnlyTransaction, error.SerializationFailure => {},
                else => {
                    std.debug.print("{s}: {t} after {d}\n", .{ sql, err, looks_count });
                    return err;
                },
            }
            self.turn();
        }
        return error.TestUnexpectedResult;
    }

    fn runAll(self: *Pair, index: usize, sql: []const u8) !void {
        var result = try self.members[index].session.execSQL(sql);
        defer result.close(gpa);
        const rows = result.rows orelse return;
        while (try rows.next()) |next| {
            var row = next;
            row.deinit();
        }
    }

    fn look(context: *anyopaque, arena: Allocator) Allocator.Error!quorum_mod.State {
        const member: *Member = @ptrCast(@alignCast(context));
        const servers = try arena.alloc(quorum_mod.Server, 2);
        const does_lead = member.pair.leader == member.index;
        for (servers, 0..) |*server, index| server.* = .{
            .id = @intCast(index + 1),
            .host = if (index == 0) "10.0.0.1" else "two.example",
            .port = 5433,
            .is_this = index == member.index,
            .is_leader = index == member.pair.leader,
            .membership = .voter,
            .is_there = if (does_lead or index == member.index) true else null,
            .log_index = if (does_lead or index == member.index) 26 else null,
        };
        return .{ .servers = servers, .log_index = 26, .applied_index = 25, .applied_at = 1_000 };
    }

    fn leads(context: *anyopaque) bool {
        const member: *Member = @ptrCast(@alignCast(context));
        const pair = member.pair;
        if (pair.leader != member.index) return false;
        const looks_left = pair.looks_left orelse return true;
        if (looks_left > 0) {
            pair.looks_left = looks_left - 1;
            return true;
        }
        pair.looks_left = null;
        pair.leader = member.other().index;
        pair.term += 1;
        return false;
    }

    fn awaitNewest(context: *anyopaque) Quorum.Error!void {
        const member: *Member = @ptrCast(@alignCast(context));
        if (!leads(context)) return error.NotLeader;
        member.pair.questions_count += 1;
    }

    fn begin(context: *anyopaque) Quorum.Error!u64 {
        const member: *Member = @ptrCast(@alignCast(context));
        if (!leads(context)) return error.NotLeader;
        return member.pair.term;
    }

    fn commit(
        context: *anyopaque,
        transaction: *Transaction,
        token: u64,
    ) Quorum.Error!Quorum.Outcome {
        const member: *Member = @ptrCast(@alignCast(context));
        errdefer transaction.rollback(io);
        if (token != member.pair.term) return error.CommitLost;
        var record: std.ArrayList(u8) = .empty;
        defer record.deinit(gpa);
        const has_changed = transaction.write_changes(io, gpa, &record, 1 << 24) catch
            return error.StorageFailed;
        if (!has_changed) {
            transaction.rollback(io);
            return .unchanged;
        }
        if (member.pair.failure) |failure| {
            member.pair.failure = null;
            return failure;
        }
        applyTo(member.other().first.storage, record.items) catch return error.StorageFailed;
        transaction.commit(io) catch return error.StorageFailed;
        if (member.pair.steps_down) {
            member.pair.leader = member.other().index;
            member.pair.term += 1;
        }
        member.pair.steps_down = false;
        return .committed;
    }

    fn applyTo(storage: *Storage, record: []const u8) !void {
        var transaction: Transaction = undefined;
        try storage.store.begin_write(&transaction, io, .none);
        errdefer transaction.rollback(io);
        try transaction.apply_changes(io, record);
        try transaction.commit(io);
    }
};

/// The sum of a BIGINT is a NUMERIC.
const sum_of_n = "SELECT CAST(sum(n) AS BIGINT) FROM t";

test "servers that lead in turn change the same rows" {
    var pair: Pair = undefined;
    try pair.open();
    defer pair.close();
    try pair.run(0, "CREATE TABLE t (id INTEGER PRIMARY KEY, n BIGINT)");
    try pair.run(0, "INSERT INTO t VALUES (1, 0), (2, 0), (3, 0)");
    var expected: i64 = 0;
    for (0..30) |round| {
        const leader = pair.leader;
        // Not as many transactions as before, so that their numbers do not go together.
        for (0..round % 4 + 1) |_| {
            try pair.run(leader, "BEGIN");
            try pair.run(leader, "UPDATE t SET n = n + 1");
            try pair.run(leader, "UPDATE t SET n = n + 1 WHERE id <> 2");
            try pair.run(leader, "COMMIT");
            expected += 5;
        }
        for (0..2) |index| {
            try std.testing.expectEqual(expected, try pair.number(index, sum_of_n));
        }
        pair.turn();
    }
}

test "only the server that leads takes changes" {
    var pair: Pair = undefined;
    try pair.open();
    defer pair.close();
    try pair.run(0, "CREATE TABLE t (id INTEGER PRIMARY KEY)");
    try std.testing.expectError(error.ReadOnlyTransaction, pair.run(1, "INSERT INTO t VALUES (1)"));
    try std.testing.expectError(error.ReadOnlyTransaction, pair.run(1, "CREATE TABLE u (id INT)"));
    const standby = &pair.members[1].session;
    try std.testing.expectEqualStrings("on", standby.settingValue("transaction_read_only").?);
    try std.testing.expectEqualStrings("on", standby.settingValue("in_hot_standby").?);
    try std.testing.expectEqual(0, try pair.number(1, "SELECT count(*) FROM t"));

    // Sessions on two servers would both have it.
    const take = "SELECT CASE WHEN pg_try_advisory_lock(1) THEN 1 ELSE 0 END";
    try std.testing.expectEqual(1, try pair.number(0, take));
    try std.testing.expectError(error.InvalidArgument, pair.number(1, take));
    const failure = standby.failure(error.InvalidArgument);
    try std.testing.expectEqualStrings("25006", failure.sqlstate);

    // For drivers that look for the server that takes changes
    const in_recovery = "SELECT CASE WHEN pg_is_in_recovery() THEN 1 ELSE 0 END";
    for (0..2) |_| {
        for (0..2) |index| {
            const member = &pair.members[index];
            try member.session.noteStandby();
            const is_standby = index != pair.leader;
            try std.testing.expectEqual(is_standby, member.session.config.isOn("in_hot_standby"));
            const answer = try pair.number(index, in_recovery);
            try std.testing.expectEqual(@intFromBool(is_standby), answer);
        }
        pair.turn();
    }
}

test "what the servers know of each other" {
    var pair: Pair = undefined;
    try pair.open();
    defer pair.close();
    const arena = std.testing.allocator;
    const followers = "SELECT application_name || ' ' || concat_ws(',', client_addr, " ++
        "client_hostname, client_port, state, sync_state, replay_lsn) FROM pg_stat_replication";
    const leader = "SELECT concat_ws(',', status, flushed_lsn, sender_host, sender_port) " ++
        "FROM pg_stat_wal_receiver";
    const places = "SELECT concat_ws(',', pg_last_wal_receive_lsn(), pg_last_wal_replay_lsn(), " ++
        "pg_last_xact_replay_timestamp() = 'epoch'::timestamptz + INTERVAL '1 ms')";
    for ([_]struct { usize, []const u8, []const u8 }{
        .{ 0, followers, "server 2 two.example,5433,streaming,quorum,0/1A" },
        .{ 1, followers, "" },
        .{ 0, leader, "" },
        .{ 1, leader, "streaming,0/1A,10.0.0.1,5433" },
        .{ 0, "SELECT pg_current_wal_lsn()::text", "0/1A" },
        .{ 0, places, "" },
        .{ 1, places, "0/1A,0/19,t" },
        .{ 1, "SELECT pg_is_wal_replay_paused()::text", "false" },
    }) |case| {
        const index, const sql, const wanted = case;
        const found = try pair.text(arena, index, sql);
        defer arena.free(found);
        try std.testing.expectEqualStrings(wanted, found);
    }
    for ([_]struct { usize, []const u8 }{
        .{ 1, "SELECT pg_current_wal_lsn()" },
        .{ 0, "SELECT pg_is_wal_replay_paused()" },
    }) |case| {
        const index, const sql = case;
        const answer = pair.text(arena, index, sql);
        try std.testing.expectError(error.InvalidArgument, answer);
        const failure = pair.members[index].session.failure(error.InvalidArgument);
        try std.testing.expectEqualStrings("55000", failure.sqlstate);
    }
    pair.turn();
    const other = try pair.text(arena, 1, followers);
    defer arena.free(other);
    const wanted = "server 1 10.0.0.1,5433,streaming,quorum,0/1A";
    try std.testing.expectEqualStrings(wanted, other);
}

test "old rows do not claim to be the newest ones" {
    var pair: Pair = undefined;
    try pair.open();
    defer pair.close();
    try pair.run(0, "CREATE TABLE t (n BIGINT)");
    try pair.run(0, "INSERT INTO t VALUES (1)");
    const standby = &pair.members[1].session;
    const sql = "SELECT n, pg_is_in_recovery() FROM t";
    var answer = try standby.execSQL(sql);
    defer answer.close(gpa);
    // The leader has one more commit, and then this server leads. The rows are still to be read.
    try pair.run(0, "UPDATE t SET n = 2");
    pair.leader = 1;
    pair.term += 1;
    var newer = try standby.execSQL(sql);
    defer newer.close(gpa);
    for ([_]*engine.QueryResult{ &answer, &newer }, 1..) |result, expected| {
        var row = (try result.rows.?.next()).?;
        defer row.deinit();
        try std.testing.expectEqual(@as(i64, @intCast(expected)), row.values[0].integer);
        try std.testing.expectEqual(result == &answer, row.values[1].boolean);
    }
}

test "a SELECT asks the other servers once" {
    var pair: Pair = undefined;
    try pair.open();
    defer pair.close();
    try pair.run(0, "CREATE TABLE t (n BIGINT)");
    try pair.run(0, "INSERT INTO t VALUES (1)");
    const session = &pair.members[0].session;
    pair.questions_count = 0;
    {
        // As in the simple protocol
        const sql = "SELECT n FROM t";
        var result = try session.execSQL(sql);
        defer result.close(gpa);
        var arena: AstArena = .init(gpa);
        defer arena.deinit();
        const description = try session.describeResult(&arena, sql, &result);
        try std.testing.expectEqualStrings("n", description.columns.?[0].name);
        try expectNumber(&result, 1);
        try std.testing.expectEqual(1, pair.questions_count);
    }
    for ([_]bool{ false, true }) |is_in_transaction| {
        // As in the extended one, whose statements are always in a transaction
        if (is_in_transaction) try pair.run(0, "BEGIN");
        const held = try session.hold();
        var statement = try session.prepare(gpa, "SELECT n + $1 FROM t");
        defer statement.close();
        try statement.bind(0, .{ .integer = 5 });
        var result = try statement.execute();
        defer result.close(gpa);
        held.letGo();
        try expectNumber(&result, 6);
        if (is_in_transaction) try pair.run(0, "COMMIT");
    }
    try std.testing.expectEqual(3, pair.questions_count);

    // A statement that changes something can be held too, and what comes after it reads that.
    const held = try session.hold();
    var statement = try session.prepare(gpa, "UPDATE t SET n = $1");
    defer statement.close();
    try statement.bind(0, .{ .integer = 7 });
    var result = try statement.execute();
    result.close(gpa);
    held.letGo();
    try std.testing.expectEqual(7, try pair.number(0, "SELECT n FROM t"));
    try std.testing.expectEqual(7, try pair.number(1, "SELECT n FROM t"));
}

test "a commit gives its rows, though another server leads then" {
    var pair: Pair = undefined;
    try pair.open();
    defer pair.close();
    try pair.run(0, "CREATE TABLE t (n BIGINT)");
    try pair.run(0, "INSERT INTO t VALUES (1)");
    const session = &pair.members[0].session;
    pair.steps_down = true;
    // As in the simple protocol
    const sql = "UPDATE t SET n = n + 1 RETURNING n AS new";
    var arena: AstArena = .init(gpa);
    defer arena.deinit();
    var described: Database.DescribedRows = .{ .arena = &arena };
    var result = try session.execDescribed(sql, &described);
    defer result.close(gpa);
    try std.testing.expectEqual(1, pair.leader);
    try std.testing.expectEqualStrings("new", described.columns.?[0].name);
    try expectNumber(&result, 2);
}

test "a statement during which the lead goes to another server says so" {
    var pair: Pair = undefined;
    try pair.open();
    defer pair.close();
    try pair.run(0, "CREATE TABLE t (id INTEGER PRIMARY KEY, n BIGINT, w TEXT)");
    try pair.run(0, "CREATE INDEX t_n ON t (n)");
    try pair.run(0, "CREATE INDEX t_w ON t USING gin (to_tsvector('simple', w))");
    try pair.run(0, "CREATE TABLE child (id INTEGER REFERENCES t ON DELETE CASCADE)");
    try pair.run(0, "CREATE MATERIALIZED VIEW sums AS SELECT sum(id) AS n FROM child");
    try pair.run(0, "CREATE FUNCTION f() RETURNS void LANGUAGE plpgsql AS $$ BEGIN " ++
        "UPDATE t SET n = n + 1; " ++
        "EXCEPTION WHEN OTHERS THEN INSERT INTO t VALUES (99, 0, 'x'); END $$");
    try pair.run(0, "INSERT INTO t SELECT i, i, 'word ' || i FROM generate_series(1, 5) AS i");
    try pair.run(0, "INSERT INTO child SELECT id FROM t");
    for ([_][]const u8{
        "INSERT INTO t VALUES (6, 6, 'six')",
        "UPDATE t SET n = n + 1, w = w || ' more' RETURNING n",
        "DELETE FROM t WHERE id = (SELECT min(id) FROM t) RETURNING id",
        "INSERT INTO t VALUES (2, 6, 'six') ON CONFLICT (id) DO UPDATE SET n = excluded.n",
        "MERGE INTO t USING (VALUES (3), (70)) AS s (id) ON t.id = s.id " ++
            "WHEN MATCHED THEN DELETE WHEN NOT MATCHED THEN INSERT VALUES (s.id, 0, 'm')",
        "SELECT f()",
        "SELECT * FROM t FOR UPDATE",
        "CREATE TABLE u AS SELECT * FROM t",
        "CREATE INDEX t_nw ON t (n, w)",
        "ALTER TABLE t ADD COLUMN more INTEGER DEFAULT 5",
        "ALTER TABLE t ALTER COLUMN n TYPE TEXT USING n::text",
        "CREATE VIEW v AS SELECT id FROM t",
        "CREATE TYPE mood AS ENUM ('sad', 'ok')",
        "CREATE SEQUENCE s",
        "SELECT nextval('s')",
        "REFRESH MATERIALIZED VIEW sums",
        "ANALYZE t",
        "REINDEX TABLE t",
        "TRUNCATE child",
        "DROP TABLE t CASCADE",
        "VACUUM",
    }) |sql| {
        try pair.expectToldOfLead(sql);
    }
}

fn expectNumber(result: *engine.QueryResult, expected: i64) !void {
    var row = (try result.rows.?.next()).?;
    defer row.deinit();
    try std.testing.expectEqual(expected, row.values[0].integer);
}

test "only a server of the group opens its database" {
    var dir = std.testing.tmpDir(.{});
    defer dir.cleanup();
    var path_buffer: [Io.Dir.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buffer, ".zig-cache/tmp/{s}/db", .{dir.sub_path});
    {
        var db = try Database.open(io, gpa, path, .{ .is_of_group = true });
        defer db.close();
        var result = try db.execSQL("CREATE TABLE t (id INTEGER PRIMARY KEY)");
        result.close(gpa);
        var transaction: Transaction = undefined;
        try db.storage.store.begin_write(&transaction, io, .none);
        transaction.note_set(@splat(1));
        errdefer transaction.rollback(io);
        try transaction.commit(io);
        try std.testing.expect(!try db.storage.isNew(io));
    }
    try std.testing.expectError(error.DataOfGroup, Database.open(io, gpa, path, .{}));
    var db = try Database.open(io, gpa, path, .{ .is_of_group = true });
    defer db.close();
    var result = try db.execSQL("INSERT INTO t VALUES (1)");
    result.close(gpa);
}

test "a transaction does not outlive the lead" {
    var pair: Pair = undefined;
    try pair.open();
    defer pair.close();
    try pair.run(0, "CREATE TABLE t (id INTEGER PRIMARY KEY)");

    // Before the commit.
    try pair.run(0, "BEGIN");
    try pair.run(0, "INSERT INTO t VALUES (1)");
    pair.leader = 1;
    pair.term += 1;
    try std.testing.expectError(error.ReadOnlyTransaction, pair.run(0, "INSERT INTO t VALUES (2)"));
    try pair.run(0, "ROLLBACK");
    // Who has read as from the leader does not get anything older afterwards.
    try std.testing.expectError(error.NotLeader, pair.number(0, "SELECT count(*) FROM t"));

    // It has led again meanwhile.
    pair.turn();
    try pair.run(0, "BEGIN");
    try pair.run(0, "INSERT INTO t VALUES (1)");
    pair.term += 2;
    try std.testing.expectError(error.SerializationFailure, pair.run(0, "COMMIT"));
    try std.testing.expectEqual(0, try pair.number(0, "SELECT count(*) FROM t"));

    // While the commit was on its way.
    pair.failure = error.CommitUnknown;
    try std.testing.expectError(error.CommitUnknown, pair.run(0, "INSERT INTO t VALUES (1)"));
    try pair.run(0, "INSERT INTO t VALUES (1)");
    try std.testing.expectEqual(1, try pair.number(1, "SELECT count(*) FROM t"));
}

test "what is built on a commit that is lost" {
    var pair: Pair = undefined; // SAFETY: `open` sets it.
    try pair.open();
    defer pair.close();
    const session = &pair.members[0].session;
    const store = &session.storage.store;
    for ([_]bool{ false, true }) |counts| {
        // As the servers have it, a commit of another session that is on its way to the others.
        var transaction: Transaction = undefined; // SAFETY: `begin_write` sets it.
        try store.begin_write(&transaction, io, .none);
        transaction.release_edit(try transaction.create(io, strata.store.page_type_min));
        try transaction.propose(io);

        // The next one can begin, and learns what became of the other one before it says a word.
        try session.pages.begin(.none);
        try std.testing.expect(!session.pages.has_durable_base);
        if (counts) try store.settle(io, transaction.lsn) else store.take_back(io);
        if (counts) {
            try transaction.commit_finish(io);
            try session.pages.awaitBase();
            try std.testing.expect(!session.pages.has_lost_lead);
            session.pages.rollback();
            continue;
        }
        try std.testing.expectError(error.Failed, transaction.commit_finish(io));
        transaction.rollback(io);
        try std.testing.expectError(error.NotLeader, session.pages.awaitBase());
        try std.testing.expect(session.pages.has_lost_lead);
        session.pages.rollback();
        try pair.run(0, "CREATE TABLE t (n INTEGER)");
        try std.testing.expectEqual(0, try pair.number(0, "SELECT count(*) FROM t"));
    }
}

/// A commit of another session that is on its way to the others when a statement begins, and is
/// lost before that can answer.
fn loseBase(transaction: *Transaction, is_writing: *const bool) !void {
    while (!@atomicLoad(bool, is_writing, .acquire)) try io.sleep(.fromMilliseconds(1), .awake);
    transaction.store.take_back(io);
    try std.testing.expectError(error.Failed, transaction.commit_finish(io));
    transaction.rollback(io);
}

test "a statement does not tell what comes from a commit that is lost" {
    var pair: Pair = undefined; // SAFETY: `open` sets it.
    try pair.open();
    defer pair.close();
    try pair.run(0, "CREATE TABLE t (id INTEGER PRIMARY KEY)");
    try pair.run(0, "INSERT INTO t VALUES (1)");
    const session = &pair.members[0].session;
    const cases = [_]struct { sql: []const u8, is_in_transaction: bool }{
        .{ .sql = "INSERT INTO t VALUES (2)", .is_in_transaction = true },
        .{ .sql = "INSERT INTO t VALUES (1)", .is_in_transaction = true },
        .{ .sql = "INSERT INTO t VALUES (1)", .is_in_transaction = false },
    };
    for (cases) |case| {
        var transaction: Transaction = undefined; // SAFETY: `begin_write` sets it.
        try session.storage.store.begin_write(&transaction, io, .none);
        transaction.release_edit(try transaction.create(io, strata.store.page_type_min));
        try transaction.propose(io);
        var losing = try io.concurrent(loseBase, .{ &transaction, &session.pages.is_writing });
        if (case.is_in_transaction) try pair.run(0, "BEGIN");
        try std.testing.expectError(error.NotLeader, pair.run(0, case.sql));
        try losing.await(io);
        if (!case.is_in_transaction) continue;
        try std.testing.expectError(error.TransactionError, pair.run(0, "SELECT 1"));
        try pair.run(0, "ROLLBACK");
    }
    try std.testing.expectEqual(1, try pair.number(0, "SELECT count(*) FROM t"));
}

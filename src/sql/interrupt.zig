//! Lets a statement stop long before its end: because its client or another session asks for that,
//! or because it has run for longer than `statement_timeout`, or its transaction for longer than
//! `transaction_timeout`.
//!
//! What reads and changes rows says with each of them that it goes on. It does not know for whom it
//! works, so that is the session whose statement this thread runs.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;

const Database = @import("engine.zig").Database;

pub const Error = error{
    /// The statement has to stop. Its database knows why.
    Stopped,
};

/// When a statement has to stop, and why.
pub const Deadline = struct {
    at: Io.Timestamp,
    of: enum { statement, transaction },
};

/// The settings that limit the time of a statement and of a transaction, in milliseconds. 0 is no
/// limit. Each statement asks for them several times, so they are read once for all until somebody
/// changes a setting.
pub const Limits = struct {
    /// What `ConfigManager.other_revision` was.
    revision: ?u64 = null,
    statement_ms: i64 = 0,
    transaction_ms: i64 = 0,

    fn of(db: *Database) Limits {
        const revision = db.config.other_revision;
        if (db.time_limits.revision != revision) db.time_limits = .{
            .revision = revision,
            .statement_ms = db.config.milliseconds("statement_timeout"),
            .transaction_ms = db.config.milliseconds("transaction_timeout"),
        };
        return db.time_limits;
    }
};

/// The one of a statement that begins now.
pub fn deadlineOf(db: *Database) ?Deadline {
    const limits: Limits = .of(db);
    if (limits.statement_ms == 0 and limits.transaction_ms == 0) return null;
    const now = Io.Clock.awake.now(db.io);
    const own = timeAfter(now, limits.statement_ms);
    const last = transactionEnd(db) orelse timeAfter(now, limits.transaction_ms) orelse {
        return if (own) |at| .{ .at = at, .of = .statement } else null;
    };
    if (own) |at| if (at.nanoseconds < last.nanoseconds) return .{ .at = at, .of = .statement };
    return .{ .at = last, .of = .transaction };
}

/// When the open transaction has to end. Null if there is none, or no `transaction_timeout`.
pub fn transactionEnd(db: *Database) ?Io.Timestamp {
    const txn = &(db.current_txn orelse return null);
    return timeAfter(txn.began_at, Limits.of(db).transaction_ms);
}

fn timeAfter(start: Io.Timestamp, limit_ms: i64) ?Io.Timestamp {
    if (limit_ms == 0) return null;
    return start.addDuration(.fromMilliseconds(limit_ms));
}

/// A look at the clock costs more than many rows do.
const rows_between_looks = 64;

threadlocal var session: ?*Database = null;
threadlocal var rows_left: u8 = rows_between_looks;

/// For tests: how often a statement may still say that it goes on, before it has to stop.
pub threadlocal var rows_until_stop: ?u32 = null;

/// From now on, this thread works for `db`. Returns whom it has worked for.
pub fn begin(db: *Database) ?*Database {
    defer session = db;
    return session;
}

/// `outer` is what `begin` has returned.
pub fn end(outer: ?*Database) void {
    session = outer;
}

/// The session whose statement this thread runs, if there is one.
pub fn current() ?*Database {
    return session;
}

/// When the transaction of the statement has begun, in microseconds since 1970. Null if this thread
/// runs none.
pub fn transactionTime() ?i64 {
    const db = session orelse return null;
    return db.catalog.transaction_time;
}

/// For each row that a statement reads or changes, and for each round of a loop that can be long.
pub inline fn goOn() Error!void {
    if (builtin.is_test) try countForTest();
    rows_left -= 1;
    if (rows_left == 0) return look();
}

fn countForTest() Error!void {
    const left = rows_until_stop orelse return;
    const db = session orelse return;
    if (left == 0) return stop(db, "57014", "canceling statement due to user request");
    rows_until_stop = left - 1;
}

/// Before the statement waits, and for what takes as long as many rows.
pub fn look() Error!void {
    rows_left = rows_between_looks;
    const db = session orelse return;
    switch (db.advisory_locks.wish.load(.monotonic)) {
        .none => {},
        .stop => return stop(db, "57014", "canceling statement due to user request"),
        .leave => {
            const text = "terminating connection due to administrator command";
            return stop(db, "57P01", text);
        },
    }
    const deadline = db.deadline orelse return;
    if (Io.Clock.awake.now(db.io).nanoseconds < deadline.at.nanoseconds) return;
    return switch (deadline.of) {
        .statement => stop(db, "57014", "canceling statement due to statement timeout"),
        .transaction => stop(db, transaction_over.sqlstate, transaction_over.text),
    };
}

/// What a server says to a client whose transaction has taken too long, before it ends the
/// session.
pub const transaction_over = struct {
    pub const sqlstate = "25P04";
    pub const text = "terminating connection due to transaction timeout";
};

/// Whether the last statement had to stop because of `transaction_timeout`.
pub fn isTransactionOver(db: *const Database) bool {
    return std.mem.eql(u8, &db.detail.sqlstate, transaction_over.sqlstate);
}

/// For what the statement waits for: `timeout`, or the time that is left for the statement if that
/// is less.
pub fn timeoutFor(db: *const Database, timeout: Io.Timeout) Io.Timeout {
    const deadline = db.deadline orelse return timeout;
    const own: Io.Timeout = .{ .deadline = .{ .raw = deadline.at, .clock = .awake } };
    const given = timeout.toTimestamp(db.io) orelse return own;
    return if (given.raw.nanoseconds < deadline.at.nanoseconds) .{ .deadline = given } else own;
}

fn stop(db: *Database, sqlstate: *const [5:0]u8, text: []const u8) Error {
    db.detail.set(error.Stopped, sqlstate, null, "{s}", .{text});
    return error.Stopped;
}

/// A block with EXCEPTION has caught that the statement has to stop, so it goes on.
pub fn forget(db: *Database) void {
    db.deadline = null;
    db.advisory_locks.goOn();
    if (builtin.is_test) rows_until_stop = null;
}

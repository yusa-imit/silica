//! Lets a statement stop long before its end: because its client or another session asks for that,
//! or because it has run for longer than `statement_timeout`.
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
    if (Io.Clock.awake.now(db.io).nanoseconds < deadline.nanoseconds) return;
    return stop(db, "57014", "canceling statement due to statement timeout");
}

/// For what the statement waits for: `timeout`, or the time that is left for the statement if that
/// is less.
pub fn timeoutFor(db: *const Database, timeout: Io.Timeout) Io.Timeout {
    const deadline = db.deadline orelse return timeout;
    const own: Io.Timeout = .{ .deadline = .{ .raw = deadline, .clock = .awake } };
    const given = timeout.toTimestamp(db.io) orelse return own;
    return if (given.raw.nanoseconds < deadline.nanoseconds) .{ .deadline = given } else own;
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

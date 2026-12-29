//! Lets a conversion or a function say why it fails. Only the error goes up from there, and says
//! little: they do not know the session, so they tell the one whose statement this thread runs.

const interrupt = @import("interrupt.zig");

/// How many reasons there were, for who wants to know whether there is a new one.
threadlocal var count: u32 = 0;

pub fn total() u32 {
    return count;
}

/// Returns `err`, and the statement that fails with it says this.
pub fn give(
    err: anytype,
    sqlstate: *const [5:0]u8,
    comptime format: []const u8,
    args: anytype,
) @TypeOf(err) {
    count +%= 1;
    const db = interrupt.current() orelse return err;
    db.detail.set(err, sqlstate, null, format, args);
    return err;
}

/// More about the last reason.
pub fn explain(comptime format: []const u8, args: anytype) void {
    const db = interrupt.current() orelse return;
    db.detail.explain(format, args);
}

/// What the user can do about the last reason.
pub fn suggest(comptime format: []const u8, args: anytype) void {
    const db = interrupt.current() orelse return;
    db.detail.suggest(format, args);
}

/// The last reason is about a literal of the statement.
pub fn pointAt(err: anyerror, literal: []const u8) void {
    const db = interrupt.current() orelse return;
    db.pointAt(err, literal);
}

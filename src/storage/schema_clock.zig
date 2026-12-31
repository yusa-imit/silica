//! Schema clock — tells whether two commits have the same tables.
//!
//! A session keeps what it has read of the schema for its next statements. Most commits only change
//! rows, so the number of a commit says little about that. The clock moves with every commit that
//! changes the schema, and stands between two times while one is on its way.
//!
//! Thread-safety: all sessions of the process share one.

const std = @import("std");
const assert = std.debug.assert;

pub const SchemaClock = struct {
    /// How many commits that change the schema have begun and ended.
    begun: std.atomic.Value(u64) = .init(0),
    ended: std.atomic.Value(u64) = .init(0),

    /// For whoever has the turn to write, before anybody can see what the commit changes. `end` has
    /// to follow.
    pub fn begin(self: *SchemaClock) void {
        _ = self.begun.fetchAdd(1, .seq_cst);
    }

    /// Everybody who begins to read sees what the commit has changed, or nobody ever will.
    pub fn end(self: *SchemaClock) void {
        const ended = self.ended.fetchAdd(1, .seq_cst);
        assert(ended < self.begun.load(.seq_cst));
    }

    /// Null while a commit that changes the schema is on its way. The same time before and after a
    /// snapshot was taken is the time of the snapshot, and all with this time have the same schema.
    pub fn now(self: *const SchemaClock) ?u64 {
        // In this order: none was on its way when `ended` was read if `begun` is not more now.
        const ended = self.ended.load(.seq_cst);
        const begun = self.begun.load(.seq_cst);
        assert(ended <= begun);
        return if (ended == begun) begun else null;
    }
};

test "the clock moves with each commit, and has no time meanwhile" {
    var clock: SchemaClock = .{};
    const first = clock.now().?;
    clock.begin();
    try std.testing.expectEqual(null, clock.now());
    clock.begin();
    clock.end();
    try std.testing.expectEqual(null, clock.now());
    clock.end();
    try std.testing.expect(clock.now().? != first);
    try std.testing.expectEqual(clock.now(), clock.now());
}

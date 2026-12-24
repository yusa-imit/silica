//! Scope guard that keeps `error.Canceled` out of storage code.
//!
//! A page write, a WAL commit or a checkpoint must not stop halfway because its task was canceled,
//! and the layers above map unknown errors to a generic failure, which would swallow the request.
//! Inside the scope a cancel request stays pending; the task sees it at its next cancelation point.

const std = @import("std");
const Io = std.Io;

/// `const guard: Uncancelable = .begin(io); defer guard.end();`. Scopes may nest.
pub const Uncancelable = struct {
    io: Io,
    previous: Io.CancelProtection,

    /// Blocks cancelation of the calling task until `end`.
    pub fn begin(io: Io) Uncancelable {
        return .{ .io = io, .previous = io.swapCancelProtection(.blocked) };
    }

    /// Restores the protection that was active at `begin`.
    pub fn end(self: Uncancelable) void {
        const active = self.io.swapCancelProtection(self.previous);
        std.debug.assert(active == .blocked or self.previous == .unblocked);
    }
};

// ── Tests ────────────────────────────

test "a cancel request is seen after the outermost guard, not inside it" {
    const Task = struct {
        /// Returns whether the request arrived once cancelation was allowed again.
        fn run(io: Io, started: *Io.Event) error{CanceledInside}!bool {
            {
                const outer: Uncancelable = .begin(io);
                defer outer.end();
                {
                    const inner: Uncancelable = .begin(io);
                    defer inner.end();
                }
                started.set(io);
                // The request arrives during this sleep, which must still run to its end.
                io.sleep(.fromMilliseconds(50), .awake) catch return error.CanceledInside;
            }
            for (0..500) |_| io.sleep(.fromMilliseconds(10), .awake) catch return true;
            return false;
        }
    };
    const io = std.testing.io;
    var started: Io.Event = .unset;
    var future = try io.concurrent(Task.run, .{ io, &started });
    started.waitUncancelable(io);
    try std.testing.expect(try future.cancel(io));
}

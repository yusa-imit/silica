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

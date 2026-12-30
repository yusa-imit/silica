//! SIGTERM and SIGINT, which is Ctrl+C, end the server. The clients hear of it and the database is
//! closed, so that the next start has no log to read.

const builtin = @import("builtin");
const std = @import("std");
const posix = std.posix;

const Server = @import("server.zig").Server;

/// What a signal ends. It comes at any time, so it can only be a global.
var server: std.atomic.Value(?*Server) = .init(null);

/// The first signal ends the server, and has its usual effect after that: the second one ends the
/// process at once. `wanted` has to live as long as the process.
pub fn endOnSignal(wanted: *Server) void {
    if (builtin.os.tag == .windows) return;
    server.store(wanted, .release);
    const action: posix.Sigaction = .{
        .handler = .{ .handler = handle },
        .mask = posix.sigemptyset(),
        .flags = posix.SA.RESETHAND | posix.SA.RESTART,
    };
    for ([_]posix.SIG{ .TERM, .INT }) |signal| {
        var before: posix.Sigaction = undefined;
        posix.sigaction(signal, null, &before);
        // A shell has started the process in the background, or `nohup` has.
        if (before.handler.handler == posix.SIG.IGN) continue;
        posix.sigaction(signal, &action, null);
    }
}

fn handle(signal: posix.SIG) callconv(.c) void {
    _ = signal;
    const running = server.load(.acquire) orelse return;
    running.end();
}

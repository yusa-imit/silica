//! Opens the socket on which a server waits for clients.
//!
//! `std.Io` can listen too, but its `reuse_address` also sets `SO_REUSEPORT`. Then a second server
//! gets the same port without an error, and the system gives each client to one of the two, which
//! may have different databases. Without that option a restarted server cannot have its port back
//! until the connections of the old one have timed out. So this sets `SO_REUSEADDR` alone, as
//! PostgreSQL does.
//!
//! Windows gives a port back at once, and there `SO_REUSEADDR` is what lets two servers share it.
//!
//! Allocation: none.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const net = std.Io.net;
const posix = std.posix;

/// Darwin cannot set it when it makes the socket.
const has_cloexec = @hasDecl(posix.SOCK, "CLOEXEC") and !builtin.os.tag.isDarwin();

pub const Error = error{
    /// Another server listens there.
    AddressInUse,
    /// No interface of this machine has the address.
    AddressUnavailable,
    /// Low ports are for the administrator.
    AccessDenied,
    SocketFailed,
};

const SocketAddress = extern union {
    any: posix.sockaddr,
    ip4: posix.sockaddr.in,
    ip6: posix.sockaddr.in6,
};

/// Listen at `address`, or if its port is 0, at any port that is free. `backlog` is how many
/// clients may connect at the same moment.
pub fn listen(io: std.Io, address: net.IpAddress, backlog: u31) Error!net.Server {
    if (builtin.os.tag == .windows) {
        return address.listen(io, .{ .kernel_backlog = backlog }) catch |err| switch (err) {
            error.AddressInUse => error.AddressInUse,
            error.AddressUnavailable => error.AddressUnavailable,
            else => error.SocketFailed,
        };
    }
    var target: SocketAddress = switch (address) {
        .ip4 => |ip4| .{ .ip4 = .{
            .port = std.mem.nativeToBig(u16, ip4.port),
            .addr = @bitCast(ip4.bytes),
        } },
        .ip6 => |ip6| .{ .ip6 = .{
            .port = std.mem.nativeToBig(u16, ip6.port),
            .flowinfo = ip6.flow,
            .addr = ip6.bytes,
            .scope_id = ip6.interface.index,
        } },
    };
    var target_len: posix.socklen_t = switch (address) {
        .ip4 => @sizeOf(posix.sockaddr.in),
        .ip6 => @sizeOf(posix.sockaddr.in6),
    };

    const handle = try openSocket(target.any.family);
    errdefer _ = posix.system.close(handle);
    const on = std.mem.toBytes(@as(c_int, 1));
    posix.setsockopt(handle, posix.SOL.SOCKET, posix.SO.REUSEADDR, &on) catch
        return error.SocketFailed;
    try check(posix.system.bind(handle, &target.any, target_len));
    // Two servers can come this far at the same moment. Only one of them can listen
    try check(posix.system.listen(handle, backlog));

    try check(posix.system.getsockname(handle, &target.any, &target_len));
    var bound = address;
    bound.setPort(std.mem.bigToNative(u16, switch (address) {
        .ip4 => target.ip4.port,
        .ip6 => target.ip6.port,
    }));
    assert(bound.getPort() != 0);
    return .{ .socket = .{ .handle = handle, .address = bound }, .options = {} };
}

/// Lets small answers go out at once. Otherwise each one waits until the client has confirmed the
/// one before, and that can take the client 40 ms. Also finds out, some hours later, that a client
/// is gone which never said so.
///
/// `std` has no way to do this on Windows, where the server is as slow as it was.
pub fn setClientOptions(client: net.Stream) void {
    if (builtin.os.tag == .windows) return;
    const on = std.mem.toBytes(@as(c_int, 1));
    const options = [_]struct { i32, u32 }{
        .{ posix.IPPROTO.TCP, posix.TCP.NODELAY },
        .{ posix.SOL.SOCKET, posix.SO.KEEPALIVE },
    };
    for (options) |option| {
        // Fails if the client is gone by now. The first read tells that. `posix.setsockopt` would
        // end the server then, because Darwin says that the arguments are wrong.
        const level, const name = option;
        _ = posix.system.setsockopt(client.socket.handle, level, name, &on, on.len);
    }
}

/// A TCP socket that programs started by this one do not inherit.
fn openSocket(family: posix.sa_family_t) Error!posix.socket_t {
    const flags: u32 = posix.SOCK.STREAM | if (has_cloexec) posix.SOCK.CLOEXEC else 0;
    const result = posix.system.socket(family, flags, posix.IPPROTO.TCP);
    try check(result);
    const handle: posix.socket_t = @intCast(result);
    errdefer _ = posix.system.close(handle);
    if (!has_cloexec) {
        const close_on_exec: usize = posix.FD_CLOEXEC;
        try check(posix.system.fcntl(handle, posix.F.SETFD, close_on_exec));
    }
    return handle;
}

fn check(result: anytype) Error!void {
    return switch (posix.errno(result)) {
        .SUCCESS => {},
        .ADDRINUSE => error.AddressInUse,
        .ADDRNOTAVAIL => error.AddressUnavailable,
        .ACCES, .PERM => error.AccessDenied,
        else => error.SocketFailed,
    };
}

test "a port has one server, and is free again when that one is gone" {
    try testPort(.{ .ip4 = .loopback(0) });
    testPort(.{ .ip6 = .loopback(0) }) catch |err| switch (err) {
        // Not every machine has IPv6
        error.AddressUnavailable, error.SocketFailed => {},
        else => return err,
    };
}

test "small answers go out at once" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const io = std.testing.io;
    var server = try listen(io, .{ .ip4 = .loopback(0) }, 8);
    defer server.deinit(io);
    const near = try server.socket.address.connect(io, .{ .mode = .stream });
    defer near.close(io);
    const far = try server.accept(io);
    defer far.close(io);

    setClientOptions(far);
    var value: c_int = 0;
    var len: posix.socklen_t = @sizeOf(c_int);
    const level, const name = .{ posix.IPPROTO.TCP, posix.TCP.NODELAY };
    const bytes = std.mem.asBytes(&value);
    try check(posix.system.getsockopt(far.socket.handle, level, name, bytes, &len));
    try std.testing.expect(value != 0);
}

fn testPort(address_any: net.IpAddress) !void {
    const io = std.testing.io;
    var server = try listen(io, address_any, 8);
    const address = server.socket.address;
    try std.testing.expectError(error.AddressInUse, listen(io, address, 8));

    // The side that closes first keeps the port of the connection for a while
    const near = try address.connect(io, .{ .mode = .stream });
    const far = try server.accept(io);
    far.close(io);
    near.close(io);
    server.deinit(io);

    var next = try listen(io, address, 8);
    defer next.deinit(io);
    try std.testing.expectEqual(address.getPort(), next.socket.address.getPort());
}

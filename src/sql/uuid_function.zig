//! The functions of the extension `uuid-ossp`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const Database = @import("engine.zig").Database;
const EvalError = @import("executor.zig").EvalError;
const Value = @import("executor.zig").Value;

const Uuid = [16]u8;

/// The names that others are in, for the versions 3 and 5. They differ in one byte.
pub const Namespace = enum(u8) { dns = 0x10, url = 0x11, oid = 0x12, x500 = 0x14 };

pub fn namespace(
    comptime own: Namespace,
) fn (*Database, Allocator, []const Value) EvalError!Value {
    return struct {
        fn call(_: *Database, _: Allocator, _: []const Value) EvalError!Value {
            return .{ .uuid = .{
                0x6b, 0xa7, 0xb8, @backingInt(own), 0x9d, 0xad, 0x11, 0xd1,
                0x80, 0xb4, 0x00, 0xc0,             0x4f, 0xd4, 0x30, 0xc8,
            } };
        }
    }.call;
}

pub fn nil(_: *Database, _: Allocator, _: []const Value) EvalError!Value {
    return .{ .uuid = @splat(0) };
}

pub fn random(db: *Database, _: Allocator, _: []const Value) EvalError!Value {
    var uuid: Uuid = undefined;
    db.io.random(&uuid);
    return .{ .uuid = withVersion(uuid, 4) };
}

/// The versions 3 and 5: always the same one for a name.
pub fn ofName(
    comptime Hash: type,
    comptime version: u4,
) fn (*Database, Allocator, []const Value) EvalError!Value {
    return struct {
        fn call(_: *Database, _: Allocator, arguments: []const Value) EvalError!Value {
            var hash: Hash = .init(.{});
            hash.update(&arguments[0].uuid);
            hash.update(arguments[1].text);
            var digest: [Hash.digest_length]u8 = undefined;
            hash.final(&digest);
            return .{ .uuid = withVersion(digest[0..16].*, version) };
        }
    }.call;
}

/// The version 1: the time, in steps of 100 nanoseconds since 1582, and who has made it. PostgreSQL
/// has the address of the network card there, and random bytes for `uuid_generate_v1mc`. Here they
/// are random for both, and the same for a session.
pub fn ofTime(db: *Database, _: Allocator, _: []const Value) EvalError!Value {
    const from_1582_to_1970 = 0x01b21dd213814000;
    const now = Io.Clock.real.now(db.io).nanoseconds;
    const wanted: u64 = @intCast(@divFloor(now, 100) + from_1582_to_1970);
    const maker = &db.uuid_maker;
    if (maker.last_time == 0) {
        db.io.random(&maker.node);
        maker.node[2] |= 1; // No network card has such an address.
    }
    const time = @max(wanted, maker.last_time + 1);
    maker.last_time = time;
    var uuid: Uuid = undefined;
    std.mem.writeInt(u32, uuid[0..4], @truncate(time), .big);
    std.mem.writeInt(u16, uuid[4..6], @truncate(time >> 32), .big);
    std.mem.writeInt(u16, uuid[6..8], @truncate(time >> 48), .big);
    uuid[8..16].* = maker.node;
    return .{ .uuid = withVersion(uuid, 1) };
}

/// What the version 1 needs from one to the next.
pub const Maker = struct {
    /// 0 before the first one.
    last_time: u64 = 0,
    /// The two bytes of the clock sequence and the six of the node.
    node: [8]u8 = undefined,
};

fn withVersion(bytes: Uuid, version: u4) Uuid {
    var uuid = bytes;
    uuid[6] = uuid[6] & 0x0f | @as(u8, version) << 4;
    uuid[8] = uuid[8] & 0x3f | 0x80;
    return uuid;
}

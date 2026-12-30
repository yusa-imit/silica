//! The functions of the extension `uuid-ossp`, and those that PostgreSQL has without it since 17
//! and 18: `uuidv7()`, `uuid_extract_timestamp(uuid)` and their like.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const arithmetic = @import("arithmetic.zig");
const Database = @import("engine.zig").Database;
const EvalError = @import("executor.zig").EvalError;
const time_zone = @import("time_zone.zig");
const Value = @import("executor.zig").Value;

const Uuid = [16]u8;
const from_1582_to_1970 = 0x01b21dd213814000; // In steps of 100 nanoseconds.
const ns_per_ms = 1_000_000;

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

/// The version 7: the milliseconds since 1970, a fraction of one in 12 bits, and random bytes. The
/// ones of a session come in their order. An interval moves the time that it holds.
pub fn inOrder(db: *Database, _: Allocator, arguments: []const Value) EvalError!Value {
    const step_min = ns_per_ms / (1 << 12) + 1; // So much is seen in the fraction.
    const maker = &db.uuid_maker;
    var time: i96 = @max(Io.Clock.real.now(db.io).nanoseconds, maker.last_in_order + step_min);
    maker.last_in_order = time;
    if (arguments.len > 0) {
        const micros: i64 = @intCast(@divFloor(time, 1000));
        const moved = try arithmetic.movedIn(&time_zone.session, micros, arguments[0].interval);
        time = @as(i96, moved) * 1000 + @mod(time, 1000);
    }
    const fraction: u16 = @intCast(@divFloor(@mod(time, ns_per_ms) * (1 << 12), ns_per_ms));
    var uuid: Uuid = undefined;
    const millis: u96 = @bitCast(@divFloor(time, ns_per_ms));
    std.mem.writeInt(u48, uuid[0..6], @truncate(millis), .big);
    std.mem.writeInt(u16, uuid[6..8], fraction, .big);
    db.io.random(uuid[8..]);
    return .{ .uuid = withVersion(uuid, 7) };
}

/// When one of the versions 1 and 7 was made. NULL for the others.
pub fn timeOf(_: *Database, _: Allocator, arguments: []const Value) EvalError!Value {
    const uuid = &arguments[0].uuid;
    const micros: i64 = switch (versionOf(uuid) orelse return .null_value) {
        1 => micros: {
            const high: u64 = std.mem.readInt(u16, uuid[6..8], .big) & 0x0fff;
            const middle: u64 = std.mem.readInt(u16, uuid[4..6], .big);
            const time = high << 48 | middle << 32 | std.mem.readInt(u32, uuid[0..4], .big);
            break :micros @divFloor(@as(i64, @intCast(time)) - from_1582_to_1970, 10);
        },
        7 => @as(i64, std.mem.readInt(u48, uuid[0..6], .big)) * 1000,
        else => return .null_value,
    };
    return .{ .timestamptz = micros };
}

/// NULL for one that is not made as RFC 9562 says.
pub fn versionNumber(_: *Database, _: Allocator, arguments: []const Value) EvalError!Value {
    return .{ .integer = versionOf(&arguments[0].uuid) orelse return .null_value };
}

fn versionOf(uuid: *const Uuid) ?u4 {
    return if (uuid[8] & 0xc0 == 0x80) @intCast(uuid[6] >> 4) else null;
}

/// What the versions 1 and 7 need from one to the next.
pub const Maker = struct {
    /// 0 before the first one.
    last_time: u64 = 0,
    /// The nanoseconds of the last one of the version 7.
    last_in_order: i96 = 0,
    /// The two bytes of the clock sequence and the six of the node.
    node: [8]u8 = undefined,
};

fn withVersion(bytes: Uuid, version: u4) Uuid {
    var uuid = bytes;
    uuid[6] = uuid[6] & 0x0f | @as(u8, version) << 4;
    uuid[8] = uuid[8] & 0x3f | 0x80;
    return uuid;
}

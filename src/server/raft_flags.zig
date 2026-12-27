//! The arguments with which a server is one of a group (`group.zig`).

const std = @import("std");
const sailor = @import("sailor");
const synod = @import("synod");
const group_mod = @import("group.zig");

const Allocator = std.mem.Allocator;
const Nodes = synod.group.Nodes;
const Options = group_mod.Options;
const Writer = std.Io.Writer;

pub const definitions = [_]sailor.arg.FlagDef{
    .{
        .name = "raft-nodes",
        .type = .string,
        .help = "Servers that share the database: 1=10.0.0.1:5433,2=10.0.0.2:5433,...",
    },
    .{ .name = "raft-id", .type = .string, .help = "Which one of raft-nodes this server is" },
    .{
        .name = "raft-dir",
        .type = .string,
        .help = "Where the log of the group is (default: <database>-raft)",
    },
    .{
        .name = "raft-name",
        .type = .string,
        .help = "Name of the group, the same on all its servers (default: silica)",
    },
    .{
        .name = "raft-timeout",
        .type = .string,
        .help = "Milliseconds without the leader until another one takes over (default: 1000)",
    },
    .{
        .name = "raft-log-size",
        .type = .string,
        .help = "Memory and disk for the log, 8 times the largest transaction (default: 128mb)",
    },
    .{
        .name = "raft-leave",
        .type = .bool,
        .help = "Take the database of a server out of its group for good, so that it opens alone",
    },
};

/// What the other arguments say.
pub const Server = struct { database_path: []const u8, host: []const u8, port: u16 };

/// Returns null if the server is alone. If something is wrong with the arguments, `problem` has a
/// sentence about it. `flags` is a parser of sailor.
pub fn read(
    arena: Allocator,
    flags: anytype,
    server: Server,
    problem: *Writer,
) !?Options {
    const nodes_text = flags.getString("raft-nodes", "");
    const id_text = flags.getString("raft-id", "");
    if (nodes_text.len == 0) {
        if (id_text.len == 0) return null;
        try problem.writeAll("raft-id is for a server of a group, and raft-nodes has to name it");
        return error.InvalidOptions;
    }
    const nodes = Nodes.parse(arena, nodes_text) catch |err| {
        switch (err) {
            error.OutOfMemory => return err,
            error.TooManyNodes => try problem.print("raft-nodes has more than {d} servers", .{
                synod.group.nodes_max,
            }),
            error.InvalidNodes => try problem.writeAll("raft-nodes has to name each server of " ++
                "the group once, like this: 1=10.0.0.1:5433,2=10.0.0.2:5433,3=10.0.0.3:5433"),
        }
        return error.InvalidOptions;
    };
    const directory = try std.fmt.allocPrint(arena, "{s}-raft", .{server.database_path});
    const options: Options = .{
        .id = std.fmt.parseInt(u32, id_text, 10) catch 0,
        .nodes = nodes,
        .name = flags.getString("raft-name", "silica"),
        .timeout_ms = try number(flags, "raft-timeout", "1000", 100, 60_000, problem),
        .log_bytes_max = try size(flags, "raft-log-size", "128mb", problem),
        .directory = flags.getString("raft-dir", directory),
        .host = server.host,
    };
    try check(&options, server.port, problem);
    return options;
}

fn check(options: *const Options, port: u16, problem: *Writer) !void {
    const own = synod.group.first_check(&options.nodes, options.id) catch |err| {
        try problem.writeAll(switch (err) {
            error.NodeMissing => "raft-id has to be the number of this server in raft-nodes",
            error.NodeNotMember => "only this server can have a + in raft-nodes, which says " ++
                "that it comes into a group that the others make up",
            error.NoMember => "raft-nodes has no server that is in the group already",
        });
        return error.InvalidOptions;
    };
    if (own.port == port) return;
    try problem.print("raft-nodes says that this server, {d}, has port {d}, but it has {d}", .{
        own.id, own.port, port,
    });
    return error.InvalidOptions;
}

fn number(
    flags: anytype,
    comptime name: []const u8,
    default: []const u8,
    min: u32,
    max: u32,
    problem: *Writer,
) !u32 {
    const value = std.fmt.parseInt(u32, flags.getString(name, default), 10) catch 0;
    if (value >= min and value <= max) return value;
    try problem.print("{s} has to be a number from {d} to {d}", .{ name, min, max });
    return error.InvalidOptions;
}

/// Bytes, or with kb, mb or gb.
fn size(flags: anytype, comptime name: []const u8, default: []const u8, problem: *Writer) !u32 {
    if (parseSize(flags.getString(name, default))) |bytes| {
        const is_possible = bytes >= Options.log_bytes_min and bytes <= std.math.maxInt(u32);
        if (is_possible) return @intCast(bytes);
    }
    try problem.print("{s} has to be a size from {d}mb to 4095mb", .{
        name, Options.log_bytes_min >> 20,
    });
    return error.InvalidOptions;
}

fn parseSize(text: []const u8) ?u64 {
    const units = [_]struct { []const u8, u6 }{ .{ "kb", 10 }, .{ "mb", 20 }, .{ "gb", 30 } };
    for (units) |unit| {
        if (!std.ascii.endsWithIgnoreCase(text, unit[0])) continue;
        const count = std.fmt.parseInt(u32, text[0 .. text.len - 2], 10) catch return null;
        return @as(u64, count) << unit[1];
    }
    return std.fmt.parseInt(u64, text, 10) catch null;
}

/// Why a server of a group could not start, or null if it is something else.
pub fn describe(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.DataOfOneServer => "The database has something in it that the others of the group " ++
            "do not have. Start this server alone in raft-nodes, and add the others with " ++
            "RAFT ADD.",
        error.DataLeftGroup => "The database is not the one that raft-dir belongs to. If it is " ++
            "to be one of a group again, begin with an empty raft-dir.",
        error.PagesTooSmall => "The pages of the database are too small for a group.",
        error.LogLost => "The database is of a server of a group, but raft-dir does not have " ++
            "its log. It cannot go on under its number: remove it with RAFT REMOVE, and add it " ++
            "as a new one that is empty.",
        error.AnotherNode => "raft-dir belongs to a server with another number.",
        error.InvalidNodes => "The file \"server\" in raft-dir is damaged.",
        else => null,
    };
}

test "a size has a unit or none" {
    const testing = std.testing;
    try testing.expectEqual(128 << 20, parseSize("128mb"));
    try testing.expectEqual(4 << 30, parseSize("4GB"));
    try testing.expectEqual(1000, parseSize("1000"));
    for ([_][]const u8{ "", "mb", "1.5gb", "-1", "12tb" }) |wrong| {
        try testing.expectEqual(null, parseSize(wrong));
    }
}
